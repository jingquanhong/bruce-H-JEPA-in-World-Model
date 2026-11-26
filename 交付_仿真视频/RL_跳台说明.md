# RL 策略跳上 2 cm 台阶（成功）

**视频：`RL_跳上2cm台阶.mp4`（36 秒，放慢 6 倍，真实物理 + 中文逐帧标注）**

## 结果：成功

- 双脚落在 2 cm 平台顶面上，连续站稳 **42 帧 / 0.84 秒**
- 躯干竖直度 0.94（约 20° 前倾，像人落地后的缓冲姿态），**没有翻跟斗、没有跌倒**
- 质心前移到平台中心附近（x=0.191 m，平台中心 0.15 m）

## 怎么做到的

用仓库已有的 PPO（`scripts/data/bruce/train_crossing_ppo.py`）训练出的策略，
checkpoint 为 `output/bruce_rl_20261115/round_01/best_reward.pt`。
这个策略在之前的训练里学会了"往前走"的能力；在"跳上 2cm 台"任务下评估时，
它把这套能力用在了跳上台面上。

## 与解析路线的对比

- 解析（基于模型）路线：姿态能稳、但水平速度建不起来（vx≈0.08 < 需求 0.28），落点差几厘米，始终失败
- RL 路线：通过探索学到了非直觉的动作序列，双脚成功上台并站稳 0.84 秒 —— 你建议的这条路线是对的

## 复现

```bash
cd scripts/data/bruce
export PYOPENGL_PLATFORM=egl GENESIS_HEADLESS=1
python eval_jump_policy.py \
  --checkpoint ../../output/bruce_rl_20261115/round_01/best_reward.pt \
  --height 0.02 --center 0.15 --thickness 0.15 --episodes 1 \
  --video ../../交付_仿真视频/RL_跳上2cm台阶.mp4
```

## 边界

这是**仿真**结果，不是实机。仓库口径仍是：仿真正确 ≠ 实物可执行。
实机电机关闭，全程未连接、未下发任何指令。
