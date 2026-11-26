# 实施计划：仿真中让 BRUCE 双足跳上障碍物顶面（论文 arXiv:2304.00536 四阶段复现）

更新时间：2026-11-17。目标平台高度 **5 cm**（论文实机已验证的台阶跳高度）。
本轮只做 Genesis 仿真，**不涉及实机、不使能电机**。

---

## 1. 现状与缺口（已实测）

仿真链路今天实跑可用（`scripts/data/bruce/probe_jump.py`，ax=4, az=18：t=0.9 s 离地，
apex 0.46 m，1.2 s `loss_of_balance`）。归档 37 次跳跃试验 **0 次通过**候选筛选：
24 次失衡、10 次 WBC QP 不可行、3 次 QP 不收敛。

当前 `probe_jump.py` 的目标是「**跳过**」——落点 `landing_x >= 0.24`，落在障碍物**后面**的地面，
接触高度写死 `.025`。本轮改为「**跳上**」：落在障碍物顶面。

### 四处定向改造

| 缺口 | 现状 | 目标 |
|---|---|---|
| G1 落点几何 | `landing_x>=.24`（箱后地面），接触高 `.025` | 双脚落在平台顶面 z=0.05，x 在平台面内 |
| G2 平台几何 | 障碍箱沿 x 仅 0.05 m 深，而脚掌 TOE+HEEL=0.0945 m | 平台 x 深 0.15 m、y 宽 0.30 m、高 0.05 m，且 `fixed` |
| G3 论文落脚修正 | 未接入 | 接入 Eq. 18-22 动量反馈落脚修正 |
| G4 推蹬参考 | `push_com + 0.5*a*s²` 粗暴斜坡，az>=18 时 WBC PrimalInfeasible | 离线质心动量轨迹优化（论文 Sec. III）产参考，QP 精修 |

### 必须先算清的物理账（决定可行性）

站立基座高 0.35 m。落到 0.05 m 平台顶面，质心在触地瞬间需比起跳时高 5 cm：

- 触地净上升 `Δh=0.05` → 起跳竖直速度 `vz >= sqrt(2*9.81*0.05) = 0.99 m/s`
- 飞行时间 `T = 2*vz/g ≈ 0.20 s`
- 若平台前沿离脚尖 0.05 m（近台）→ `vx ≈ 0.25 m/s`；若需跳 0.15 m（远台）→ `vx ≈ 0.75 m/s`，发射角 37°
- 质心动能 ≈ `0.5*4.53*(vz^2+vx^2)`：近台 ≈ 2.3 J，远台 ≈ 4.0 J；抬高 5 cm 再加 2.2 J
- 单腿膝关节 ±10.5 N·m × 0.20 m 腿长 ≈ 52 N/腿，双腿约 104 N ≈ 2.4 倍体重

**结论：竖直方向够（已有试验 CoM 升 11 cm），远距离横跳吃紧。所以平台距离是首要扫参维度，
默认从「近台」起步，而不是一步跳 0.15 m。**

---

## 2. 论文四阶段 → 代码落点对照

论文：*Design of a Jumping Control Framework with Heuristic Landing for Bipedal Robots*
(Zhang, Shen, Liu, Hong, arXiv:2304.00536v1)

| 论文阶段 | 论文式 | 本仓库落点 | 状态 |
|---|---|---|---|
| ① 离线质心动量轨迹优化 | Sec. III | 新建 `scripts/data/bruce/jump_traj_opt.py` | **新建** |
| ② 腾空动量反馈落脚修正 | Eq. 18-22 | `output/bruce_jump_paper_20261116/jump_core.py::landing_targets` | 已有，**接线** |
| ③ 腾空关节 PD | Eq. 23 | `jump_core.py::flight_pd` | 已有，**接线/交叉校验** |
| ④ 全身 QP 低层 | Eq. 24-25 | `jump_core.py::JumpQP`；实时低层沿用 `support_wbc.SupportController`（同构：接触力为规划变量、摩擦锥、τ/电流约束） | 已有，**交叉校验** |

论文用 Drake/SNOPT 离线求解，本仓库无 Drake。**替代方案**：解析分段 + CoM-ZMP 一致性 QP 精修，
用 `osqp`/`clarabel` 求解，接触时序（双脚地面 → 腾空 → 双脚平台）、单侧接触力、摩擦锥、
关节限位、τ/电流上限全部显式进约束。仍然是零训练解析路线，不引入 RL。

> 低层沿用 `support_wbc` 的理由：它已是 Eq. 24-25 的同构实现（浮动基座动力学 + 接触扳手为
> 规划变量 + 摩擦棱锥 + 扭矩/电流上限 + 关节限位前瞻 + 真实脚底支撑锥 `SoleGeometry`），
> 且 37 次试验证明它能在 Genesis 里稳定求解。重写一套 QP 只会引入新的不可行点。

---

## 3. 模块清单

### 新建

| 文件 | 职责 |
|---|---|
| `scripts/data/bruce/jump_traj_opt.py` | 论文阶段①：离线质心动量轨迹优化。输入平台几何/起跳目标，输出 `reference.json`（逐时刻 CoM p/v/a、身体姿态、足端时序、质心动量、接触计划）。含 **可达性/能量预检**：所需冲量超 τ/电流预算时直接报不可行，不浪费 GPU |
| `scripts/data/bruce/jump_onto.py` | 主仿真脚本：四阶段状态机 + 论文②③④ 接线 + 判据 + 视频/HDF5/JSON 产出 |
| `output/jump_onto_20261117/` | 产出目录：视频、HDF5、指标 JSON、离线参考 |

### 修改

| 文件 | 改动 |
|---|---|
| `scripts/data/bruce/bruce_env.py` | `box_specs` 支持 `fixed` 与 `mass`（平台必须是固定体，否则踩上去会下沉/推走）。默认行为不变 |
| `scripts/data/bruce/support_wbc.py` | 落地阶段支持「支撑面在平台上」：足端目标 z 抬到平台顶，接触判据改用平台面；加落地缓冲段（膝关节柔性 + CoP 从脚跟过渡到全脚） |
| `output/bruce_jump_paper_20261116/jump_core.py` | 不改算法；仅在必要时补 `landing_targets` 的边界与平台约束入口 |

### 复用（不改）

`bruce_expert.py`（`_pose`/`ik`/足部几何常量）、`support_reference.py`（CoP 采集）、
`flight_wbc.py`（腾空逆动力学）、`qualification.py`（BEAR↔关节变换、电流换算）、
`bruce_signals.py`（信号保真列定义）、`collect_bruce.py::H5Writer`（HDF5 契约）、`world.py`（契约源头）。

---

## 4. 四阶段状态机（`jump_onto.py`）

```
P1 准备 (prepare)   双支撑站立，重心前移，累积冲量；CoP 在双脚支撑多边形内
P2 蹬伸 (push)      跟踪阶段①离线参考的 CoM 加速度 + 质心动量目标；接触相位不变
P3 腾空 (flight)    Eq.23 关节 PD 跟踪收腿/伸腿目标；
                    Eq.18-22 用实时质心动量修正落脚点（x 前移/后移 + 双脚间距）
P4 落地 (landing)    平台上双脚接触；先脚跟制动再过渡到全脚；膝关节缓冲吸收冲击；
                    恢复站立并保持 1 s
```

阶段切换判据：P2→P3 用「接触力 < 2 N 或 双脚踝高 > 0.045 m 或 到达释放高度」；
P3→P4 用「平台面接触力 > 4 N」；全程监控倾角 > 8° 或基座高 < 0.18 m → `loss_of_balance` 提前中止。

**论文②（Eq. 18-22）接线细节**：腾空期每帧从 Genesis 状态取质心线动量与角动量，
按 `landing_targets(nominal, linear_momentum, angular_momentum, gains, lower, upper, minimum_width)`
修正双脚目标 x/y；`lower/upper` 由平台面与腿长给出；饱和后若双脚间距被破坏则拒绝该帧修正并保持上一次落点。

---

## 5. 硬判据（`candidate_screen_passed`）

全部满足才算通过，任一不满足都记录失败原因：

| 判据 | 阈值 |
|---|---|
| 双脚在平台顶面 | 两脚 sole z ∈ [0.045, 0.055] m |
| 落点在平台面内 | 两脚 x 与平台中心偏差 ≤ 0.04 m |
| 双脚间距 | ≥ 0.12 m（不交叉） |
| 平台未移动 | 位移 < 1 mm |
| 力矩 | τ_peak ≤ 10.5 N·m |
| 电流 | I_peak ≤ 29.99 A |
| 落地站稳 | 触地后 ≥ 1.0 s，\|v_com\| < 0.1 m/s，倾角 < 2° |
| 无小腿触台 | 膝/胫部不得接触平台立面 |

`autonomous_success` 仍保持 `False` —— 仿真正确不等于实物可执行，这与仓库既有口径一致。

---

## 6. 产出物

1. **视频**：`output/jump_onto_20261117/videos/episode_XXX.mp4`，25 fps，沿用
   `collect_bruce.py` 的 imageio + `scene.camera.render()` 写法。相机需重新对准平台。
2. **HDF5**：`output/jump_onto_20261117/jump_onto.h5`，用 `collect_bruce.H5Writer`，
   严格复刻 `world.py` 契约（`ep_offset`/`ep_len`/`ep_idx`/`ep_meta`，Blosc lz4 clevel=5 + SHUFFLE）。
   列集合沿用 `bruce_signals` 的 REAL/DERIVED/SIM 分类；额外加跳跃阶段标签列 `jump_phase`。
3. **指标 JSON**：`output/jump_onto_20261117/metrics.json`，每 trial 记录
   离地时刻、apex、落点误差、平台位移、τ/电流峰值、是否站稳、失败原因、判据逐项明细。

---

## 7. 执行顺序（每步都可单独验证）

| 步 | 内容 | 通过标志 |
|---|---|---|
| S1 | `bruce_env` 加 `fixed`/`mass`；建 5 cm 平台场景；**纯静态**确认机器人能双脚站在平台上（不跳） | 站在平台上 ≥1 s，判据除跳跃项外全绿 |
| S2 | `jump_traj_opt.py`：离线生成推蹬参考 + 可达性预检 | 输出参考文件；预检给出「所需 vz/vx 与力矩预算」对照 |
| S3 | `jump_onto.py` 打通 P1→P2→P3（不要求落上），测出实际 vz/vx 与离地姿态 | 记录到真实起跳速度 |
| S4 | 接入 Eq.18-22 落脚修正 + P4 落地到地面 | 能站稳在地面，判据除高度项外全绿 |
| S5 | P4 目标改为平台顶面，扫平台距离（0.05/0.08/0.12 m） | 至少一档通过全部判据 |
| S6 | 产出三件套（视频 / HDF5 / 指标 JSON），写 `output/jump_onto_20261117/README.md` | 产出齐全且判据可复现 |

**回退策略**：若 S5 全档不通过，先看是不是能量/力矩预算不足（预检会提前告知），
再决定是否降目标（4 cm 平台 / 更近距离 / 允许扶墙）。不接受「放宽判据让它通过」。

---

## 8. 已知风险

1. **力矩饱和**：现有试验 τ 常年打到 10.5 N·m 上限，推蹬余量可能不足 → 预检阶段提前暴露。
2. **WBC QP 不可行**：高 az 时 PrimalInfeasible（10/37 次）→ 改用阶段①参考的 ZMP 一致性推蹬，
   保证 CoM 加速度与支撑多边形相容。
3. **落地冲击**：平台比地面硬，触地瞬间冲量可能超限 → P4 加膝关节缓冲与脚跟制动分阶段。
4. **仿真与实物差距**：仿真的 τ/电流换算未标定（IQ2TORQUE=0.35、±5% 增益误差），
   平台摩擦与机器人足底摩擦均取仿真值 → 结论只能作为实机前的可行性参考。
5. **论文原型与本机不同**：论文报告的是 5 cm 台阶跳，但其双足原型比 BRUCE-OP 更小更轻，
   表格参数不可直接复制到本机。
