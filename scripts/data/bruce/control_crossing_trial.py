#!/usr/bin/env python3
"""Interactive single-environment physics trials, never a success-data exporter.

Starts paused. Each trial records its controls and actual torque-driven physics.
There is no training, root actuation, phase bypass, or motor-limit override.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk
import torch

from crossing_verified_env import VerifiedCrossingEnv
from guided_crossing_reference import GuidedCrossingReference
from train_crossing_noarm_ppo import ActorCritic
from train_crossing_verified import TraceWriter, write_json


PHASES = ['转移重心 / 抬第一只脚', '第一只脚前送', '第一只脚落地',
          '转移重心 / 抬第二只脚', '第二只脚前送', '第二只脚落地', '站稳']
CHECKS = ['重心进入支撑脚投影', '重心速度 < 0.12 m/s', '支撑脚接触地面',
          '实际鞋底基本水平', '支撑脚承重 > 70%']


class Workbench:
    def __init__(self, args):
        self.args = args
        self.out = args.out.resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.lock = (self.out.parent/'.single_gpu_training.lock').open('a+')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if shutil.disk_usage(self.out).free < 9*2**30:
            raise RuntimeError('Insufficient free disk for diagnostic traces')
        torch.set_num_threads(1)
        self.env = VerifiedCrossingEnv(n_envs=1, seed=13, height=.01, thickness=.02,
            center=.10, max_steps=750, randomize=False, waypoints=True,
            com_guidance=True, guided_reference=True, motor_realism=True,
            action_filter=.15, residual_scale=.35, camera=True, render_env_idx=0)
        ckpt = torch.load(args.checkpoint, map_location=self.env.device, weights_only=False)
        if ckpt['obs_dim'] != self.env.obs_dim:
            raise ValueError('Checkpoint observation dimensions do not match')
        self.model = ActorCritic(self.env.obs_dim).to(self.env.device).eval()
        self.model.load_state_dict(ckpt['model'])
        self.window = tk.Tk()
        self.window.title('BRUCE 越障 · 可控短试验（默认暂停）')
        self.window.geometry('1280x865+20+35')
        self.window.configure(bg='#101721')
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.running = False
        self.closed = False
        self.trial_no = 0
        self.steps = 0
        self.frames = []
        self.block = 0
        self.finished = False
        self.message = '已暂停：点击单步观察，或开始一个有时限的试验。'
        self.next_render = 0.
        self.last_phase = 0
        self.phase_started = 0
        self.status = self.label(self.window, '', 13)
        self.status.pack(anchor='w', padx=18, pady=(12, 6))
        body = tk.Frame(self.window, bg='#101721')
        body.pack(fill='both', expand=True, padx=12)
        left = tk.Frame(body, bg='#101721')
        left.pack(side='left', fill='both', expand=True)
        self.picture = tk.Label(left, bg='#101721')
        self.picture.pack(fill='both', expand=True)
        self.metrics = self.label(left, '', 11)
        self.metrics.pack(anchor='w', pady=8)
        self.gates = self.label(left, '', 11)
        self.gates.pack(anchor='w', pady=(0, 8))
        right = tk.Frame(body, bg='#192535', width=380)
        right.pack(side='right', fill='y', padx=(12, 0))
        self.label(right, '控制本次仿真', 15).pack(fill='x', padx=12, pady=12)
        buttons = tk.Frame(right, bg='#192535')
        buttons.pack(fill='x', padx=12)
        for text, callback in [('开始 / 继续', self.play), ('暂停', self.pause),
                               ('单步 20 ms', self.single_step), ('保存并停止本次', self.stop_trial)]:
            tk.Button(buttons, text=text, command=callback, font=('Noto Sans CJK SC', 11)).pack(fill='x', pady=3)
        self.mode = tk.StringVar(value='已训练策略（确定性）')
        self.label(right, '以下设置在“应用并复位”后生效', 10).pack(fill='x', padx=12, pady=(15, 4))
        ttk.Combobox(right, textvariable=self.mode, state='readonly', width=27,
                     values=['已训练策略（确定性）', '仅参考动作（零策略残差）']).pack(padx=12, fill='x')
        self.params = {}
        for key, title, lo, hi, value, resolution in [
            ('lift_clearance_cm', '抬脚余量：高出障碍（cm）', 1., 6., 2.5, .5),
            ('forward_margin_cm', '落脚中心：超出障碍后沿（cm）', 5., 10., 6., .5),
            ('time_scale', '阶段时间倍率（越大越慢）', 1., 2., 1., .1),
            ('com_shift_cm', '重心侧移目标（cm）', 3., 8., 7.59, .1),
            ('residual_scale', '策略残差幅度', 0., .5, .35, .05)]:
            var = tk.DoubleVar(value=value)
            self.params[key] = var
            tk.Scale(right, variable=var, from_=lo, to=hi, resolution=resolution,
                     orient='horizontal', label=title, length=330,
                     bg='#192535', fg='white', highlightthickness=0,
                     font=('Noto Sans CJK SC', 10)).pack(fill='x', padx=12, pady=2)
        tk.Button(right, text='应用设置并复位新试验（保持暂停）', command=self.new_trial,
                  font=('Noto Sans CJK SC', 10)).pack(fill='x', padx=12, pady=10)
        tk.Button(right, text='保存并退出', command=self.close,
                  font=('Noto Sans CJK SC', 10)).pack(fill='x', padx=12, pady=3)
        self.label(self.window,
            '固定障碍：宽 50 × 厚 2 × 高 1 cm。阶段长期不推进、跌倒或超时会自动暂停。'
            '\n调参试验单独保存，不计入自主成功数据；电机限制与严格越障判据保持生效。', 10
        ).pack(anchor='w', padx=18, pady=8)
        self.new_trial()
        signal.signal(signal.SIGTERM, lambda *_: self.close())
        signal.signal(signal.SIGINT, lambda *_: self.close())
        self.window.after(20, self.tick)
        if args.self_test:
            self.test_initial = self.steps
            self.window.after(1000, self.self_test_start)

    def label(self, parent, text, size):
        return tk.Label(parent, text=text, bg='#101721', fg='#edf3fa', anchor='w',
                        justify='left', font=('Noto Sans CJK SC', size))

    def log_event(self, name, **data):
        with (self.out/'controls.jsonl').open('a') as f:
            f.write(json.dumps(dict(event=name, unix=time.time(), trial=self.trial_no,
                                    control_step=self.steps, **data), ensure_ascii=False)+'\n')

    def flush(self):
        if self.frames:
            self.block += 1
            self.writer.block(self.block, self.frames, [])
            self.frames.clear()

    def persist(self):
        if not self.trial_no:
            return
        self.flush()
        write_json(self.trial_out/'status.json', dict(steps=self.steps, running=self.running,
            finished=self.finished, message=self.message, phase=int(self.env.phase[0]),
            diagnostic_only=True, eligible_for_success_dataset=False,
            strict_screen_pass=bool(self.env.last['success'][0]) if self.steps else False,
            motor_limits_enabled=True, root_actuation=False, updated_unix=time.time()))

    def new_trial(self):
        self.running = False
        self.persist()
        values = {k: float(v.get()) for k,v in self.params.items()}
        try:
            plan = GuidedCrossingReference(self.env,
                lift_clearance=values['lift_clearance_cm']/100,
                forward_margin=values['forward_margin_cm']/100,
                time_scale=values['time_scale'], com_shift=values['com_shift_cm']/100)
        except Exception as exc:
            self.message = f'参考动作生成失败，未应用：{exc}'
            self.refresh()
            return
        self.env.reference_plan = plan
        self.env.residual_scale = values['residual_scale']
        self.env.reset(torch.arange(1, device=self.env.device))
        self.env.observe()
        self.policy_mode = self.mode.get()
        self.trial_no += 1
        self.trial_out = self.out/f'trial_{self.trial_no:03d}'
        self.trial_out.mkdir()
        config = dict(**values, mode=self.policy_mode, checkpoint=str(self.args.checkpoint),
            diagnostic_only=True, eligible_for_success_dataset=False, motor_realism=True,
            height=.01, thickness=.02, center=.10, control_dt=.02,
            max_sim_seconds=15, phase_stall_limit='max(3 seconds, 2.5 * phase duration)')
        write_json(self.trial_out/'config.json', config)
        np.savez(self.trial_out/'reference.npz', q=plan.q.cpu().numpy(),
                 feet=plan.feet.cpu().numpy(), durations_s=plan.duration.cpu().numpy())
        self.writer = TraceWriter(self.trial_out, 1, config)
        self.steps = self.block = self.phase_started = self.last_phase = 0
        self.frames = []
        self.finished = False
        self.message = '新试验已暂停；参数已应用。'
        self.log_event('new_trial', config=config)
        self.refresh(render=True)
        self.persist()

    def play(self):
        if self.finished:
            self.message = '本次已结束。请点“应用设置并复位新试验”。'
        else:
            self.running = True
            self.message = '运行中；可随时暂停或保存停止。'
            self.log_event('play')
        self.refresh()

    def pause(self):
        self.running = False
        self.message = '已暂停；物理与计时都已停止推进。'
        self.log_event('pause')
        self.persist()
        self.refresh()

    def stop_trial(self):
        self.running = False
        self.finished = True
        self.message = '已保存并停止本次；可调整参数后复位。'
        self.log_event('stop_trial')
        self.persist()
        self.refresh()

    def single_step(self):
        self.running = False
        if not self.finished:
            self.advance()
            if not self.finished:
                self.message = '单步完成：推进 20 ms，现已暂停。'
            self.log_event('single_step')
            self.persist()
        self.refresh(render=True)

    @torch.no_grad()
    def advance(self):
        env = self.env
        before = env.snapshot()
        action = (self.model.actor(env.obs) if self.policy_mode.startswith('已训练')
                  else torch.zeros((1,10), device=env.device))
        _, reward, done, _ = env.step(action)
        after = env.snapshot()
        frame = {**before, 'next_qpos': after['qpos'], 'next_qvel': after['qvel'],
                 'action': action, 'reward': reward, **env.last,
                 'diagnostic_only': torch.ones(1, dtype=torch.bool, device=env.device)}
        self.frames.append({k: v.detach().cpu().numpy() for k,v in frame.items()})
        self.steps += 1
        if float(env.last['root_control_force'].abs().max()) > 1e-7:
            raise RuntimeError('Unexpected root force')
        phase = int(env.phase[0])
        if phase != self.last_phase:
            self.phase_started = self.steps
            self.last_phase = phase
        stall = (self.steps-self.phase_started)*env.dt > max(3., 2.5*float(env.reference_plan.duration[phase]))
        if bool(done[0]) or stall:
            self.running = False
            self.finished = True
            self.message = (f'自动停止：回合结果代码 {int(env.last["outcome"][0])}。' if bool(done[0])
                            else f'自动停止：阶段 {phase} 超时未推进，请查看未通过的支撑条件。')
            self.log_event('automatic_stop', reason=self.message)
            self.persist()
        elif len(self.frames) >= 100:
            self.flush()
            self.persist()

    def refresh(self, render=False):
        env = self.env
        phase = int(env.phase[0])
        self.status.config(text=f'{"运行中" if self.running else "已暂停"} · 试验 {self.trial_no} · '
            f'仿真 {self.steps*env.dt:.2f} s · 阶段 {phase}：{PHASES[phase]}\n{self.message}')
        feet_target, _ = env.goals()
        active = int(env.active_foot()[0])
        actual = env.state[6][0,active].cpu().numpy()*100
        target = feet_target[0,active].cpu().numpy()*100
        support = env.support_status()
        checks = support['support_checks'][0].cpu().tolist()
        self.gates.config(text='抬脚前检查（支撑投影采用包围框近似）：\n' +
            '    '.join(f'{"✓" if yes else "✗"} {name}' for name,yes in zip(CHECKS[:3],checks[:3]))+'\n'+
            '    '.join(f'{"✓" if yes else "✗"} {name}' for name,yes in zip(CHECKS[3:],checks[3:])) +
            f'\n重心距支撑边界 {float(support["support_margin_m"][0])*100:.2f} cm；'
            f'承重 {float(support["support_load_fraction"][0])*100:.1f}%')
        current = float(env.last['motor_current_peak'].max()) if self.steps else 0.
        self.metrics.config(text=f'当前控制：{self.policy_mode}\n摆动脚中心 x / z：实际 {actual[0]:.2f} / {actual[2]:.2f} cm，'
            f'目标 {target[0]:.2f} / {target[2]:.2f} cm\n'
            f'参考计时 {float(env.phase_elapsed[0]):.2f} / {float(env.reference_plan.duration[phase]):.2f} s；'
            f'碰障：{"是" if bool(env.hit[0]) else "否"}；本步电流峰值 {current:.1f} A')
        if render or (self.running and time.monotonic() >= self.next_render):
            rgb = np.asarray(env.camera.render(force_render=True)[0])[...,:3]
            if rgb.std() < 2 or not np.isfinite(rgb).all():
                raise RuntimeError('Invalid camera frame')
            image = Image.fromarray(rgb.astype(np.uint8))
            image.thumbnail((780,520))
            self.photo = ImageTk.PhotoImage(image)
            self.picture.config(image=self.photo)
            self.next_render = time.monotonic()+.15

    def tick(self):
        if self.closed:
            return
        try:
            if self.running:
                self.advance()
                self.refresh()
        except Exception as exc:
            self.running = False
            self.finished = True
            self.message = f'异常停止：{exc}'
            self.log_event('error', error=repr(exc))
            self.persist()
            self.refresh()
        self.window.after(20, self.tick)

    def close(self):
        if self.closed:
            return
        self.running = False
        self.persist()
        self.log_event('exit')
        self.closed = True
        self.window.destroy()

    def self_test_start(self):
        assert self.steps == self.test_initial == 0, 'Paused simulation advanced'
        self.single_step()
        assert self.steps == 1 and not self.running, 'Single step did not advance exactly once'
        self.window.after(700, self.self_test_resume)

    def self_test_resume(self):
        assert self.steps == 1, 'Pause did not hold the physical state'
        self.log_event('self_test_pause_and_step_pass')
        self.play()
        self.window.after(100, self.self_test_check)

    def self_test_check(self):
        if not self.finished:
            self.window.after(100, self.self_test_check)
            return
        write_json(self.out/'self_test.json', dict(paused_start=True, single_step_exact=True,
            pause_holds_state=True, automatic_stop=True, steps=self.steps,
            final_phase=int(self.env.phase[0]), message=self.message,
            strict_success=bool(self.env.last['success'][0])))
        print('WORKBENCH_SELF_TEST_PASSED '+str(self.out/'self_test.json'), flush=True)
        self.new_trial()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    app = Workbench(args)
    write_json(app.out/'process.json', dict(pid=os.getpid(), started_unix=time.time(),
                                          mode='interactive_simulation_only'))
    app.window.mainloop()


if __name__ == '__main__':
    main()
