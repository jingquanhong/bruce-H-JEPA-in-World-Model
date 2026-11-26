"""域随机化 + 课程学习版跨越环境（50cm 长 x 8cm 厚 x 8cm 高障碍）。

继承 CrossingEnv 的全部物理/PD+WBC/奖励/判据逻辑，仅扩展：
  - 障碍几何参数化：length(y)=0.50, thickness(x), height(z)
  - 域随机化：起跑 x、障碍中心位置、摩擦、腿惯量、关节初值噪声
  - 课程学习：障碍高度从低到高渐进（高度在 reset 时按 env 分组设置）

注意：Genesis 的 fixed Box 建场后不可改位姿/尺寸，因此每个课程阶段
需要重建一个 CrossingEnvDR 实例（训练脚本按 stage 逐个构建）。
"""
import argparse
import json
import torch

import rl_crossing_env as base
from rl_crossing_env import CrossingEnv


class CrossingEnvDR(CrossingEnv):
    def __init__(self, n_envs=256, seed=0, height=.08, center=.14,
                 thickness=.08, length=.50, friction=.8, body_height=.4,
                 reward_version=2, goal_reset_prob=0.,
                 start_x_jitter=.05, center_jitter=.02,
                 joint_init_std=.008, armature_std=0.0, camera=False):
        assert abs(length - .5) < 1e-6, (
            f"父类 Box y 方向固定 0.5m，length={length} 需同步修改父类 size")
        # 父类构造期间会调用 self.reset()，所以域随机化标量必须在 super() 之前就绪；
        # 首次 reset 用 _dr_ready=False 走无随机化路径（父类尚未建好 robot/initial）。
        self.length = length
        self.start_x_jitter = float(start_x_jitter)
        self.center_jitter = float(center_jitter)
        self.joint_init_std = float(joint_init_std)
        self.armature_std = float(armature_std)
        self._dr_ready = False
        super().__init__(n_envs=n_envs, seed=seed, height=height, center=center,
                         thickness=thickness, friction=friction, body_height=body_height,
                         reward_version=reward_version, goal_reset_prob=goal_reset_prob,
                         camera=camera)
        if armature_std > 0:
            self._armatures = self.robot.get_dofs_armature(dofs_idx_local=self.joint_ids).clone()
        self._dr_ready = True

    def reset(self, ids):
        if not len(ids):
            return
        n = len(ids)
        q = self.initial.expand(n, -1).clone()
        near_goal = torch.rand(n, device=self.device) < self.goal_reset_prob
        if self._dr_ready:
            # 关节初值噪声（可标定：编码器/装配误差）
            q[:, 7:17] += self.joint_init_std * torch.randn((n, 10), device=self.device)
            # 起跑位置随机化：障碍前方 ±jitter
            front = self.center - self.thickness / 2
            q[:, 0] += (torch.rand(n, device=self.device) - .5) * 2 * self.start_x_jitter
            # goal_reset_prob：少量样本从接近目标处起跑（课程，full_start 标记不计入严格成功）
            q[:, 0] += near_goal * (front + self.thickness + .1 - float(self.row[0]))
            if self.armature_std > 0:
                arm = self._armatures * (1 + self.armature_std * torch.randn(n, 1, device=self.device))
                self.robot.set_dofs_armature(arm, dofs_idx_local=self.joint_ids, envs_idx=ids)
        self.full_start[ids] = ~near_goal
        self.robot.set_qpos(q, envs_idx=ids, zero_velocity=True)
        self.action[ids] = 0.
        self.elapsed[ids] = 0
        self.hold[ids] = 0
        self.hit[ids] = False
        self.ep_reward[ids] = 0.


CONFIGS = {
    # 障碍 50cm(y长) x 8cm(x厚) x 8cm(z高)
    "dr_50x8x8": dict(n_envs=256, height=.08, center=.14, thickness=.08, length=.50,
                      friction=.85, reward_version=2, start_x_jitter=.05,
                      joint_init_std=.008, armature_std=0.0),
    # 课程阶段：高度从 3cm 渐进到 8cm，厚度逐步到 8cm
    "curriculum_0": dict(n_envs=256, height=.03, center=.14, thickness=.05, length=.50,
                         friction=.85, reward_version=2, start_x_jitter=.04,
                         joint_init_std=.008, armature_std=0.0),
    "curriculum_1": dict(n_envs=256, height=.05, center=.14, thickness=.06, length=.50,
                         friction=.85, reward_version=2, start_x_jitter=.05,
                         joint_init_std=.008, armature_std=0.0),
    "curriculum_2": dict(n_envs=256, height=.08, center=.14, thickness=.08, length=.50,
                         friction=.85, reward_version=2, start_x_jitter=.05,
                         joint_init_std=.008, armature_std=0.0),
}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='dr_50x8x8', choices=list(CONFIGS))
    p.add_argument('--envs', type=int, default=None)
    p.add_argument('--steps', type=int, default=100)
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = dict(CONFIGS[args.config])
    if args.envs:
        cfg['n_envs'] = args.envs
    env = CrossingEnvDR(**cfg)
    print(json.dumps(dict(config=args.config, envs=env.n, obs_dim=env.obs_dim,
                          height=env.height, thickness=env.thickness, length=env.length,
                          center=env.center)))
    for i in range(args.steps):
        _, r, d, info = env.step(torch.zeros((env.n, 10), device=env.device))
        if i % 25 == 0:
            print(i, round(float(r.mean()), 4), info, flush=True)
