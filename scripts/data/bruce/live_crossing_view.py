"""Display camera frames from the same scene and PPO rollouts being trained."""
import json
import time

import numpy as np


class LiveCrossingView:
    def __init__(self, env, fps=10, env_idx=0, control_log=None, is_stopping=lambda: False,
                 purpose='PPO 训练'):
        import tkinter as tk
        from PIL import Image, ImageTk
        self.tk, self.Image, self.ImageTk = tk, Image, ImageTk
        self.env, self.fps, self.index = env, fps, env_idx
        self.next_frame = 0.
        self.closed = False
        self.frames = 0
        self.paused = False
        self.single_steps = 0
        self.stop_requested = False
        self.control_log = control_log
        self.is_stopping = is_stopping
        self.purpose = purpose
        self.window = tk.Tk()
        self.window.title(f'BRUCE · 高{env.height*100:g}cm 厚{env.thickness*100:g}cm {purpose}实时画面')
        self.window.configure(bg='#101721')
        self.window.geometry('920x830+60+50')
        self.window.minsize(720, 700)
        self.heading = self.label(f'{purpose} · 当前物理环境的实时相机画面', 17)
        self.heading.pack(anchor='w', padx=20, pady=(15, 5))
        self.status = self.label('等待首帧……', 11)
        self.status.pack(anchor='w', padx=20)
        controls = tk.Frame(self.window, bg='#101721')
        controls.pack(fill='x', padx=20, pady=8)
        self.pause_button = tk.Button(controls, text='暂停', command=self.toggle_pause)
        self.pause_button.pack(side='left', padx=4)
        tk.Button(controls, text='单步 20 ms', command=self.single_step).pack(side='left', padx=4)
        tk.Button(controls, text='保存并停止', command=self.request_stop).pack(side='left', padx=4)
        self.controls = controls
        self.control_status = self.label('运行中', 10)
        self.control_status.pack(anchor='w', padx=20)
        self.picture = tk.Label(self.window, bg='#101721')
        self.picture.pack(fill='both', expand=True, padx=12, pady=12)
        self.details = self.label('', 11)
        self.details.pack(anchor='w', padx=20)
        self.label(f'红色为固定障碍：高 {env.height*100:g} cm、厚 {env.thickness*100:g} cm、宽 50 cm。', 11).pack(anchor='w', padx=20, pady=(8, 2))
        self.label('单步推进物理 20 ms；关窗会保存并停止。暂停时物理与训练都不推进。', 10).pack(anchor='w', padx=20, pady=(0, 15))
        self.window.protocol('WM_DELETE_WINDOW', self.request_stop)
        self.window.update()

    def label(self, text, size):
        return self.tk.Label(self.window, text=text, bg='#101721', fg='#edf3fa',
                             anchor='w', font=('Noto Sans CJK SC', size))

    def close(self):
        if not self.closed:
            self.closed = True
            self.window.destroy()

    def event(self, name):
        if self.control_log is not None:
            with self.control_log.open('a') as f:
                f.write(json.dumps(dict(event=name, unix=time.time()))+'\n')

    def toggle_pause(self):
        self.paused = not self.paused
        self.single_steps = 0
        self.pause_button.configure(text='继续' if self.paused else '暂停')
        self.control_status.configure(text='已暂停：物理不再推进' if self.paused else '运行中')
        self.event('pause' if self.paused else 'resume')

    def single_step(self):
        self.paused = True
        self.single_steps = 1
        self.pause_button.configure(text='继续')
        self.control_status.configure(text='单步后暂停')
        self.event('single_step')

    def request_stop(self):
        self.stop_requested = True
        self.control_status.configure(text='正在保存轨迹和检查点……')
        self.event('stop_requested')

    def before_step(self):
        """Called before physics; paused display keeps receiving user input."""
        while True:
            if self.stop_requested or self.closed or self.is_stopping():
                return False
            self.window.update()
            if self.stop_requested:
                return False
            if not self.paused:
                return True
            if self.single_steps:
                self.single_steps -= 1
                return True
            time.sleep(.02)

    def update(self, iteration, step, total_iterations):
        if self.closed:
            return
        self.window.update()
        if self.closed or time.monotonic() < self.next_frame:
            return
        rgb = np.asarray(self.env.camera.render(force_render=True)[0])[..., :3]
        if rgb.ndim != 3 or rgb.shape[2] != 3 or not np.isfinite(rgb).all():
            raise RuntimeError('Invalid live camera frame')
        if self.frames == 0 and rgb.astype(float).std(axis=(0, 1)).mean() < 2:
            raise RuntimeError('Blank live camera frame')
        image = self.Image.fromarray(rgb.astype(np.uint8))
        width, height = max(640, self.picture.winfo_width()), max(480, self.picture.winfo_height())
        image.thumbnail((width, height))
        self.photo = self.ImageTk.PhotoImage(image)
        self.picture.configure(image=self.photo)
        i = self.index
        full_start = bool(self.env.full_start[i])
        self.status.configure(text=f'本批第 {iteration}/{total_iterations} 轮  ·  控制步 {step}  ·  环境 {i}'
                              f'  ·  严格越障成功 {self.env.total_screen_success}')
        self.details.configure(text=f'{"完整越障尝试" if full_start else "障碍后站稳练习（不算越障成功）"}'
                               f'  |  本回合 {float(self.env.elapsed[i])*self.env.dt:.2f} s'
                               f'  |  碰过障碍：{"是" if bool(self.env.hit[i]) else "否"}'
                               f'  |  阶段 {int(self.env.phase[i])}')
        self.window.update_idletasks()
        self.frames += 1
        self.next_frame = time.monotonic() + 1. / self.fps
        if self.frames == 1:
            print(json.dumps({'live_camera_first_frame': True, 'env': i,
                              'shape': list(rgb.shape), 'same_training_scene': True}), flush=True)

    def finish(self, hold=False):
        if hold and not self.closed and not self.stop_requested and not self.is_stopping():
            self.control_status.configure(text='试验已结束，物理已停止。关闭此窗口退出。')
            for child in self.controls.winfo_children():
                child.configure(state='disabled')
            self.window.protocol('WM_DELETE_WINDOW',self.close)
            self.tk.Button(self.window,text='关闭窗口',command=self.close).pack(pady=8)
            def check_stop():
                if self.is_stopping():
                    self.close()
                elif not self.closed:
                    self.window.after(250,check_stop)
            self.window.after(250,check_stop)
            self.window.mainloop()
        else:
            self.close()
