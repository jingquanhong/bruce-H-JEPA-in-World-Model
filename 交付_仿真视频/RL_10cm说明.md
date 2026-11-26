# BRUCE 强化学习 · 10 cm 单足上台阶（成功）

**视频：`RL_10cm单足上台.mp4`（8.5 秒，真实物理回放 + 中文标注）**

## 结果：成功

- 平台高 **10 cm**（不是之前的 2 cm）
- **单足先踏上台阶**：t=0.54 s 第一只脚踏上
- **另一只脚跟上**：t=1.82 s 双脚都在台面上（脚在台面 2/2）
- 全程躯干竖直（竖直度 0.95–0.98），**没有翻跟斗**
- 画面是 Genesis 真实物理：从 128 个并行环境的采样 rollout 中锁定一次真实成功的完整轨迹（env=49，step=91），再用相同初始状态 + 相同动作序列逐步回放渲染，逐帧对应真实物理状态，无伪造、无浮动基座外力辅助

## 方法：强化学习

- 自建 `StepUpEnv`（实体台阶 + 分阶段稠密奖励）：接近 → 单脚抬起越过前沿 → 单脚踏上 → 重心转移抬基座 → 第二脚跟上 → 站稳
- PPO 训练，课程学习 2cm→5cm→10cm，共 8 个训练阶段
- checkpoint：`output/stepup_rl_20261119/c7_10cm_shallow/latest.pt`

## 必须诚实说明

- **成功率低**：10 cm 是这个小机器人的能力边界，128 个并行环境里约 1 个能完整成功（≈1%）。视频是那一次真实成功的回放，不是稳定复现。
- 落地姿态是屈膝蹲在台面上（像人上台阶后的缓冲），不是笔直站立。
- 这是**仿真**结果，不是实机。仓库口径：仿真正确 ≠ 实物可执行。实机全程未连接、未下发任何电机指令。

## 复现

```bash
cd scripts/data/bruce
export PYOPENGL_PLATFORM=egl GENESIS_HEADLESS=1
python capture_success_replay.py \
  --checkpoint ../../output/stepup_rl_20261119/c7_10cm_shallow/latest.pt \
  --height 0.10 --front 0.14 --depth 0.25 --envs 128 --steps 200 --repeat 3 \
  --video ../../交付_仿真视频/RL_10cm单足上台.mp4 \
  --report ../../交付_仿真视频/RL_10cm判定.json
```
