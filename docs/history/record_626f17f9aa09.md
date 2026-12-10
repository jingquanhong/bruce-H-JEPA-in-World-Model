<div align="center">

# Bruce & H-JEPA in World Model

**面向人形机器人的世界模型：从 Genesis 仿真越障数据采集，到实机 IMU 运动估计**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](pyproject.toml)

</div>

<div align="center">
  <img src="assets/videos/sim_comparison.jpg" width="820" alt="Genesis 仿真对比：左为基座辅助参考轨迹，右为仅腿关节驱动的先导测试（失败）"/>
  <br/>
  <em>Genesis 仿真：基座辅助参考 vs 仅腿关节驱动先导测试</em>
</div>

<div align="center">
  <a href="assets/videos/sim_crossing_5cm.mp4">
    <img src="assets/videos/sim_crossing_5cm.jpg" width="820" alt="Genesis 仿真：BRUCE 完整越过 50×4×5 cm 障碍"/>
  </a>
  <br/>
  <em><b>2026-11-26 新进展</b>：Genesis 仿真中 BRUCE 双脚完整越过 50 cm × 4 cm × 5 cm 障碍并站稳 1 秒（模型规划 + 全身控制，无强化学习、无额外支撑）</em>
</div>

---

## 这是什么

**2026-12-04：BRUCE 数据已实际接入 H-JEPA 并完成首轮训练。** 新入口为
[scripts/bruce_hjepa.py](scripts/bruce_hjepa.py)，复现实验用
[scripts/run_bruce_hjepa.sh](scripts/run_bruce_hjepa.sh)，说明见
[docs/BRUCE_HJEPA接入说明.txt](docs/BRUCE_HJEPA接入说明.txt)。
本轮共 13 条独立自由基座仿真轨迹（9 成功、4 失败，4,640 帧）；三层 H-JEPA 与单层 JEPA
均完成 40 个 epoch，按整回合划分，并将 5 cm 高障碍留作尺寸测试。
首轮候选规划器因足端预测精度不足而拒选。

**同日第二轮：配对数据与动作条件预测已完成。** 新增 16 条物理仿真分支，累计
29 条轨迹（14 成功、15 失败，8,980 帧）；新增分支来自 4 个共同初始条件，按整组划分数据。
在相同数据、观测和解码条件下，三层残差预测器的 0.24 秒验证足端水平最大 RMSE
从直接预测器的 15.9 mm 降至 6.6 mm。保留的 5 cm 高测试场景中，两条抬脚轨迹的
0.48 秒左脚底高度 RMSE 为 1.9 mm，左脚后缘水平 RMSE 为 22.4 mm，较长预测仍会漂移。
0.24 秒候选接口已能给出离线选择；尚未验证世界模型选动作后的完整闭环越障或真机成功。
入口见 [配对改进说明](docs/BRUCE_HJEPA配对改进说明.txt)、
[本轮结果](output/bruce_hjepa_paired_20261204/summary.json) 和
[对比图](output/bruce_hjepa_paired_20261204/results.png)。

**同日第三轮：未见尺寸的在线选参数已实际执行。** 使用冻结 H-JEPA，从当前观测在线生成
并选择抬脚净空候选，然后由同一个接触反馈/WBC 控制器执行。4.5 cm 高、6 cm 厚的新障碍
上，模型选择 4 cm 净空，完成双脚越障及 3 秒稳定保持；5.5 cm 高、6 cm 厚时选 2 cm 净空，
落地后触发电机保护，计为失败。固定 2 cm 净空对照同样一成功一失败，尚未证明成功率提升。
本轮只有两个独立条件；障碍尺寸由实验提供，未验证视觉测量与连续滚动规划。
见 [未见障碍首轮说明](docs/BRUCE_HJEPA未见障碍首轮实测说明.txt)、
[完整结果](output/bruce_hjepa_unseen_20261204/report.json) 和
[H-JEPA 选参数后的成功视频](output/bruce_hjepa_unseen_20261204/h45_d60_s9501_hjepa/execution.mp4)。

本仓库把四条工作线合并到一个可复现的代码库里：

1. **世界模型** —— 基于 [H-JEPA](https://github.com/kevinghst/H-JEPA) 的分层潜空间世界模型，提供 `stable_worldmodel` 的数据集契约、训练与规划链路。
2. **仿真数据** —— 用 [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) 搭建 BRUCE 人形机器人的越障采集管线，产出可直接被 H-JEPA 读取的 HDF5。
3. **实机诊断** —— Khadas 侧的 BRUCE-OP 工具链：横移请求、反馈健康门禁、离线监督者测试。
4. **模型规划越障**（2026-11-26 新增）—— 不训练、不试错，用 **LIP 质心轨迹预览 QP + 平滑足端轨迹 + 落点反馈修正 + 全身逆动力学 WBC** 在 Genesis 里完成 BRUCE **5 cm 高障碍的完整物理越障**，全程只对 10 个腿关节施加力矩，基座不受任何外力；每一回合同时导出为可被 H-JEPA 读取的 HDF5 数据集。详见 [5 cm 障碍完整越障](#仿真新进展bruce-5-cm-障碍完整越障2026-11-26)。

核心取向是**零训练、纯内推演**：不依赖强化学习试错，而是把越障动作解算成可解析复现的轨迹，并对每一步做物理复核。

> **说明**：仓库的上游血统是 H-JEPA（见 [致谢与引用](#致谢与引用)）。本仓库保留了 H-JEPA 的训练/规划代码，并在其上叠加了 BRUCE 人形机器人的数据采集与实机工具链。

---

## 仿真新进展：BRUCE 5 cm 障碍完整越障（2026-11-26）

**这是本仓库目前最重要的新结果。** 拆除双臂的 BRUCE（无臂模型，名义质量 4.264916 kg）在 Genesis 物理仿真中**双脚完整越过 50 cm × 4 cm × 5 cm 障碍、不碰障、不绕行，并在障碍后站稳 1 秒**。

点击封面播放（三条均为**物理仿真**录像，非动画、非逐帧写位姿）：

<div align="center">
  <table>
    <tr>
      <td align="center">
        <a href="assets/videos/sim_crossing_5cm.mp4">
          <img src="assets/videos/sim_crossing_5cm.jpg" width="330" alt="Genesis 仿真 5 cm 障碍完整越障（理想状态反馈）"/>
        </a>
        <br/>
        <b>5 cm 完整越障</b><br/>
        <sub>理想状态反馈 · 640×480 · 3.74 s · 50 fps</sub>
      </td>
      <td align="center">
        <a href="assets/videos/sim_crossing_5cm_sensor_noise.mp4">
          <img src="assets/videos/sim_crossing_5cm_sensor_noise.jpg" width="330" alt="Genesis 仿真 5 cm 障碍完整越障（仅传感器噪声）"/>
        </a>
        <br/>
        <b>5 cm 完整越障</b><br/>
        <sub>仅传感器噪声 · 640×480 · 3.78 s · 50 fps</sub>
      </td>
      <td align="center">
        <a href="assets/videos/sim_crossing_5cm_motor_sensor_noise.mp4">
          <img src="assets/videos/sim_crossing_5cm_motor_sensor_noise.jpg" width="330" alt="Genesis 仿真 5 cm 障碍完整越障（电机与传感器噪声）"/>
        </a>
        <br/>
        <b>5 cm 完整越障</b><br/>
        <sub>电机 + 传感器噪声 · 640×480 · 3.22 s · 50 fps</sub>
      </td>
    </tr>
  </table>
</div>

原始录像与全部记录在 [`output/crossing_noarm_ppo_verified_20261126/delivery_5cm_success_20261126/`](output/crossing_noarm_ppo_verified_20261126/delivery_5cm_success_20261126/)：三条 MP4、三个成功回合的 HDF5（RGB + 控制量 + 传感器）、以及每条录像的完整参数与逐步记录（`当前状态.json`）。

### 严格成功判据

判据写在 [crossing_verified_env.py](scripts/data/bruce/crossing_verified_env.py#L435-L449)，六条全部满足才算成功：

| # | 判据 | 实现 |
|---|---|---|
| 1 | **双脚整个足底**越过障碍远端边缘 | `crossed_full_feet(lo, pos, far)` |
| 2 | 全程**没有碰到**障碍 | 足-箱接触标志 `hit` 必须全程为假 |
| 3 | **不能绕行**：任一足 y 超出 ±0.245 m 即判失败 | `bypass` |
| 4 | 站姿达标：机身 up > 0.98、线速度 < 0.10 m/s、角速度 < 0.35 rad/s、双脚触地 | `stable` |
| 5 | 上述状态**连续保持 50 个控制步 = 1.0 s** | `hold >= 50` |
| 6 | 执行器保护无故障（转速 / 位置 / 方波力矩预算） | `KoalaActuator.guard` |

### 结果一览

| 条件 | 成功 / 总数 | 说明 |
|---|---|---|
| 理想状态反馈（无扰动） | **1 / 1** | 上方第一条录像即此回合 |
| 仅融合状态传感器噪声 | **1 / 4** | seed 303 |
| 电机 + 传感器噪声，无额外反馈延迟 | **1 / 8** | seed 401 |
| 电机 + 传感器噪声 + 5 ms 反馈延迟 | **0 / 4** | 失败模式：换脚时横向失稳 |

> **必须说清的边界**：噪声幅度是**未经实机标定的工程测试假设**，"融合状态加噪"也不等价于真机状态估计器；上表是**给定扰动假设下的仿真通过率**，不是实机成功率。重复相同种子只是复现，不是新的独立样本。当前**不能**声称"大概率能在真机上跑出来"。

### 采集到的数据集

越障成功的每一回合都同时导出为 **HDF5 数据集**（RGB + 控制量 + 传感器 + 电机量），可直接被 H-JEPA 的 `HDF5Dataset` 读取：

| 数据集 | 条件 | 回合 | 帧数 | 体积 | 说明 |
|---|---|---|---|---|---|
| [`5cm越障成功数据_理想反馈.h5`](output/crossing_noarm_ppo_verified_20261126/delivery_5cm_success_20261126/5cm越障成功数据_理想反馈.h5) | 理想状态反馈 | 1 | 187 | 7.1 MB | 上方第一条录像同源 |
| [`5cm越障成功数据_仅传感器噪声.h5`](output/crossing_noarm_ppo_verified_20261126/delivery_5cm_success_20261126/5cm越障成功数据_仅传感器噪声.h5) | 仅融合状态噪声 | 1 | 189 | 7.5 MB | 含 `sensor_proprio_substeps` |
| [`5cm越障成功数据_电机与传感器噪声.h5`](output/crossing_noarm_ppo_verified_20261126/delivery_5cm_success_20261126/5cm越障成功数据_电机与传感器噪声.h5) | 电机 + 传感器噪声 | 1 | 161 | 6.4 MB | 含 200 Hz 子步记录 |
| [`越障成功数据.h5`](output/crossing_noarm_ppo_verified_20261126/delivery_model_based_20261126/越障成功数据.h5) | 1 cm / 2 cm 障碍 | 5 | 696 | 26 MB | 最早的模型规划成功集，已通过 H-JEPA 读入验证 |

四个数据集都带 `episode_sources` 属性（源回合路径、障碍几何、随机种子、摩擦系数、逐条检查结果）。

<div align="center">
  <img src="assets/figures/crossing_5cm_dataset.png" width="900" alt="5 cm 越障采集数据：XZ 轨迹、10 个腿关节电机力矩、电机转速"/>
  <br/>
  <em>5 cm 越障采集数据（理想状态反馈）：左＝XZ 平面轨迹与障碍，中＝10 个腿关节电机力矩，右＝电机转速与触地切换</em>
</div>

<div align="center">
  <img src="assets/figures/crossing_5cm_dataset_noise.png" width="900" alt="5 cm 越障采集数据（电机与传感器噪声）"/>
  <br/>
  <em>同一条轨迹在<b>电机 + 传感器噪声</b>下的采集数据：步态形状与力矩包络保持一致</em>
</div>

#### 数据集结构

HDF5 为扁平布局（`pixels` / `action` / `proprio` 为 H-JEPA 的加载键，其余为诊断用真值列）：

| 键 | 形状 | 含义 |
|---|---|---|
| `pixels` | `(T, 224, 224, 3)` uint8 | 相机画面 |
| `action` | `(T, 40)` float32 | **40 个请求关节力矩 [N·m]**，每个控制步 4 个 5 ms 子步、时间优先 |
| `proprio` | `(T, 32)` float32 | `joint_q[10]` + `joint_dq[10]` + `base_quat_wxyz[4]` + `world_ang_vel[3]` + `world_base_vel[3]` + `foot_contacts[2]` |
| `qpos` / `qvel` | `(T, 17)` / `(T, 16)` | 仿真真值位姿与速度 |
| `next_qpos` / `next_qvel` | `(T, 17)` / `(T, 16)` | 执行本步 4 个力矩命令之后的状态 |
| `applied_motor_torque` / `motor_speed` | `(T, 4, 10)` | 电机空间实际力矩与转速（BEAR 输出轴） |
| `contact` | `(T, 2)` bool | 右/左足触地 |
| `foot_bounds` | `(T, 2, 2, 3)` | 每只脚 toe/heel 的足底包围盒 |
| `obstacle` | `(T, 5)` | `width_y, thickness_x, height_z, center_x, friction` |
| `phase` / `screen_success` / `timestamp_s` | `(T,)` | 越障相位、严格成功标志、时间戳 |
| `ep_offset` / `ep_len` | | HDF5 数据集契约（与 `stable_worldmodel` 一致） |

文件属性记录 `control_dt_s = 0.02`、`torque_dt_s = 0.005`、`domain = Genesis simulation, armless BRUCE, free floating base`、`hardware_qualified = False`。控制频率与记录频率不同：**WBC 反馈以 200 Hz 重算**，每个 20 ms 控制步下发 4 个 5 ms 力矩命令，**数据以 50 Hz 记录**。

#### 数据质量检查

每个导出回合都跑 16 项自动检查，全部通过（`数据验证.json` / `仅传感器噪声_独立数据验证.json` / `电机与传感器噪声_独立数据验证.json`）：

`complete_rgb`（画面完整）、`aligned_commands`（指令对齐）、`starts_before_obstacle`（起点在障碍前）、`full_episode`（完整回合）、`strict_terminal`（严格终止）、`settled_required_duration`（站稳满 1 s）、`no_obstacle_contact`（无碰障）、`no_root_force`（**基座控制力为 0**）、`heel_clearance`（脚跟净空）、`base_clearance`（机身净空）、`corridor`（未绕行）、`motor_envelope`（力矩在包络内）、`no_actuator_fault`、`motor_speed_guard`、`state_continuity`（状态连续）、`finite`（数值有限）。

5 cm 三个数据集的共同结论：

| 指标 | 理想反馈 | 仅传感器噪声 | 电机+传感器噪声 |
|---|---|---|---|
| 帧数 | 187 | 189 | 161 |
| 峰值电机力矩 | 6.03 N·m | 6.00 N·m | 6.03 N·m |
| 峰值电机转速 | 7.21 rad/s | 7.44 rad/s | 6.36 rad/s |
| 基座前移 | 0.200 m | 0.196 m | 0.197 m |
| 末帧脚跟 x（障碍远端 0.125 m） | 0.177 / 0.161 m | 0.177 / 0.161 m | 0.178 / 0.163 m |
| **基座最大控制力** | **0** | **0** | **0** |

> 峰值力矩 6.0 N·m 远低于 BEAR 的 10.46 N·m，峰值转速 7.4 rad/s 低于 10 rad/s 保护阈值——**电机余量是够的**，这也是这组结果值得继续做实机的原因。

#### 怎么读

```python
import h5py, numpy as np

with h5py.File('output/crossing_noarm_ppo_verified_20261126/'
               'delivery_5cm_success_20261126/5cm越障成功数据_电机与传感器噪声.h5') as f:
    pixels = f['pixels'][:]        # (161, 224, 224, 3) uint8
    action = f['action'][:]        # (161, 40) 请求关节力矩 N·m，4×10 时间优先
    proprio = f['proprio'][:]      # (161, 32) 融合状态传感器
    print(f['ep_len'][:], f.attrs['control_dt_s'], f.attrs['hardware_qualified'])
```

也可以直接走 H-JEPA 的数据集契约（`action_dim = 40`、`proprio_dim = 32`、建议 level-1 配置 `frameskip=1, num_steps=8, window_size=1`）：

```python
from stable_worldmodel.data.dataset import HDF5Dataset

ds = HDF5Dataset(
    '越障成功数据',                                   # 不含 .h5 后缀
    keys_to_load=('pixels', 'action', 'proprio'),
    cache_dir='output/crossing_noarm_ppo_verified_20261126/delivery_model_based_20261126',
    level1={'frameskip': 1, 'num_steps': 8, 'window_size': 1},
)
```

已验证：最早的 5 集成功数据集经 `HDF5Dataset` 读入通过（5 回合 / 696 transitions / 661 clips），见 [`HJEPA读取验证.json`](output/crossing_noarm_ppo_verified_20261126/delivery_model_based_20261126/HJEPA读取验证.json)。

> **两个必须记住的口径**：① 这几个数据集**只含成功回合**，因此**不能**用它估计成功率；失败回合的完整记录保留在各 `robust_*_全部试验.json` 里。② `qpos` / `qvel` / `ground_truth_*` 是**仿真评测真值标签**，不是可部署的传感器观测；噪声版本里真正给控制器用的是 `sensor_proprio_substeps`（含延迟与噪声的融合状态）。

---

## 越障是怎么做出来的：方法与算法

整条链路是**模型规划 + 全身控制**，**没有用强化学习训练**，也没有用任何"支撑"或"作弊"手段：基座 6 个自由度的控制力/力矩全程为 0，回合内不写入任何位姿（仅 reset 时做初始化），只对 10 个腿关节施加力矩。

```
障碍几何 + 初始状态
        │
        ├─(1) LIP 质心轨迹预览 QP ──────────► 质心参考 x(t) v(t) a(t) + 压力中心 COP(t)
        ├─(2) 摆动腿最小加加速度样条 ────────► 足端参考轨迹 + 相位时序
        ├─(3) 落点反馈修正 (DCM 误差) ──────► 修正后的落脚点与抬腿曲线
        │
        └─(4) 全身逆动力学 WBC (OSQP QP) ───► 10 个腿关节力矩
                 ▲                                    │
                 └──── (5) 执行器 + (6) 传感器噪声模型 ◄──┘
```

### 1. 规划层：LIP 质心轨迹预览 QP

[model_based_crossing.py](scripts/data/bruce/model_based_crossing.py) 的 `CrossingPlan` 把**线性倒立摆模型（LIPM）**离散成一个大 QP，用 OSQP 求解：

- **变量**：每个时刻的质心位置、质心速度，以及二维**压力中心（COP）**。
- **等式约束**：LIP 动力学递推 `ẍ = ω²(x − p)`（`ω = √(g/z_com)`）与首尾边界条件（起点 = 初始质心，终点 = 双脚中点）。
- **不等式约束**：COP 必须落在**当前支撑多边形内**——单支撑时是足底连成的线段，双支撑时是两只脚足底采样点的**凸包**（`ConvexHull`）。这一条同时保证质心始终有支撑点可承接。
- **目标函数**：最小化 COP 的时间平滑度与质心速度平方，使转移尽量快但不抖。

### 2. 摆动腿轨迹：最小加加速度样条

摆动腿高度用最小加加速度（min-jerk）样条抬升，水平方向用同一族曲线前送，抬脚高度 = 障碍高度 + 净空余量（本轮 25 mm）。抬脚剖面可选 `plateau`（前 1/4 抬升、中间保持）或 `cycloid`（半正弦，5 cm 试验采用）。`--x-delay 0.2` 让足**先抬起再前送**，避免蹭到障碍棱。

本轮时序（`成功参数.json`）：重心转移 0.8 s → 第一摆动 0.52 s → 双支撑 0.08 s → 第二摆动 0.65 s → 站立 1.6 s。

### 3. 落点反馈修正：基于 DCM 误差的 C² 重规划

`CaptureLanding` 用实测质心算**发散运动分量（DCM）**`ξ = com + v/ω`，与参考 `ξ_ref` 的偏差按 `e^{ω(t_end−t)}` 放大后修正第一脚的**横向落点**（限幅 ±45 mm），并用一条 C² 多项式在剩余摆动时间内重规划抬腿曲线，保证修正后依然平滑、落脚速度连续。

> 这一步只修改**腿部任务参考**，不写仿真状态、不改物理。落脚点与时序是提前解算好的，属于**开环规划 + 有限反馈修正**，尚未实现完整的在线落脚调整。

### 4. 控制层：全身逆动力学 WBC

`WalkingWBC` 用 Pinocchio 做全刚体逆动力学，OSQP 求一个 QP：

- **变量**：关节加速度 + 4 个接触点（每只脚 toe/heel）三维接触力。
- **硬约束**：浮动基座动力学等式；关节力矩 ±10.45 N·m（含 BEAR 差动映射 `motor_map`）；接触力非负 + 摩擦锥 `μ = 0.65`；支撑脚的接触法向力上限 100 N（非支撑脚为 0）。
- **软任务**：质心位置/速度跟踪（PD）、机身姿态保持、角动量阻尼、摆动腿足端位置与俯仰/偏航姿态、支撑脚零滑移锚定。
- **接触感知**：支撑腿的"已触地"以**实测接触**为准，而不是按预定时间切换——这正是 5 cm 这一版能站住的关键修正之一。

### 5. 执行器模型：Koala BEAR

[koala_actuator.py](scripts/data/bruce/koala_actuator.py) 复现原装 BRUCE 电机的工作区间：峰值力矩 10.46 N·m（1.5 s）→ 长时 3.5 N·m、力矩-转速线性包络（`K_s = 27.3 rpm/V`、`V = 14.8 V`）、一阶响应延迟 10 ms、方波力矩热预算 `10.46² × 1.5 N·m²·s`、内部 9:1 减速比到腿关节的映射。扰动注入（增益 ±2%、偏置 ±1%、力矩白噪 0.03 N·m、响应时间 ±20%）发生在**所有物理限幅之前**，不会绕过电机保护。

### 6. 反馈噪声与延迟模型

[crossing_robustness.py](scripts/data/bruce/crossing_robustness.py) 给出的是**融合状态估计器输出**的误差近似（不是原始 IMU 导航估计器）：姿态白噪 0.0007 rad、陀螺零偏 0.001 rad/s + 随机游走、编码器白噪 0.0003 rad / 速度 0.006 rad/s、位置估计 0.3 mm、速度估计 3 mm/s、接触丢包 0.1%；反馈延迟按 5 ms 步长排队，并用**测量速度做常速外推**补偿。

### 7. 复现

```bash
export PYOPENGL_PLATFORM=egl

# 5 cm 障碍完整越障（理想状态反馈），带视频录制
~/miniconda3/envs/nudt/bin/python scripts/data/bruce/run_model_crossing.py \
  --out output/crossing_5cm \
  --height .05 --thickness .04 --center .10 --body-height .4 \
  --swing .52 --second-swing .65 --transfer .8 --middle .08 \
  --landing-margin .08 --clearance .025 \
  --swing-profile cycloid --x-delay .2 \
  --cop-outward-bias .008 --settle-forward-bias .008 \
  --friction .85 --seed 13 \
  --attitude-scale .5 --com-weight 5000 --swing-weight 1000 --stance-weight 10000 \
  --contact-aware --stance-kp 50 --capture-gain .2 --early-capture \
  --video

# 同一控制器 + 传感器/电机噪声 + 5 ms 反馈延迟（更接近真机）
~/miniconda3/envs/nudt/bin/python scripts/data/bruce/run_model_crossing.py \
  --out output/crossing_5cm_noise --height .05 --thickness .04 --center .10 \
  --noise-level 1 --motor-noise-level 1 --feedback-delay-steps 1 --seed 303
```

### 8. 相关文件

| 文件 | 职责 |
|---|---|
| [model_based_crossing.py](scripts/data/bruce/model_based_crossing.py) | `CrossingPlan`（LIP+QP 规划）、`CaptureLanding`（落点反馈修正）、`WalkingWBC`（全身控制） |
| [run_model_crossing.py](scripts/data/bruce/run_model_crossing.py) | 单回合执行入口：参数、噪声注入、录像、逐步记录 |
| [crossing_verified_env.py](scripts/data/bruce/crossing_verified_env.py) | Genesis 环境与**严格成功判据**（完整越障 / 无碰障 / 不绕行 / 站稳 1 s） |
| [koala_actuator.py](scripts/data/bruce/koala_actuator.py) | Koala BEAR 执行器包络、热预算、扰动注入与保护 |
| [crossing_robustness.py](scripts/data/bruce/crossing_robustness.py) | 反馈噪声与延迟模型（种子可复现） |
| [evaluate_model_crossing_robustness.py](scripts/data/bruce/evaluate_model_crossing_robustness.py) | 固定控制器跑种子扰动套件，统计每一个结果（评测期间禁止改源码） |
| [crossing_contact_estimator.py](scripts/data/bruce/crossing_contact_estimator.py) | 由 IMU + 编码器 + 接触几何估计基座位姿/速度 |
| [crossing_lqr.py](scripts/data/bruce/crossing_lqr.py) | 局部 LQR 反馈（实验选项，默认关闭） |
| [export_model_crossing_dataset.py](scripts/data/bruce/export_model_crossing_dataset.py) | 成功回合导出为 H-JEPA 可读的 HDF5（含 16 项数据质量检查） |
| [plot_crossing_dataset.py](scripts/data/bruce/plot_crossing_dataset.py) | 从导出的 HDF5 生成轨迹 / 力矩 / 转速静态图 |
| [live_crossing_view.py](scripts/data/bruce/live_crossing_view.py) | 实时观察窗口 |
| [bruce_no_arms.urdf](BRUCE-OP-main/Simulation/models/bruce/urdf/bruce_no_arms.urdf) | 拆臂后的机器人模型（本轮全部越障仿真使用） |

---

## 实机：IMU 前进 / 后退

BRUCE 实机基于 IMU 姿态估计进行前进与后退运动。以下为实拍视频（点击封面播放）：

<div align="center">
  <table>
    <tr>
      <td align="center">
        <a href="assets/videos/real_imu_forward.mp4">
          <img src="assets/videos/real_imu_forward.jpg" width="380" alt="实机 IMU 前进"/>
        </a>
        <br/>
        <b>IMU 前进</b><br/>
        <sub>960×540 · 20.6 s · 30 fps</sub>
      </td>
      <td align="center">
        <a href="assets/videos/real_imu_backward.mp4">
          <img src="assets/videos/real_imu_backward.jpg" width="380" alt="实机 IMU 后退"/>
        </a>
        <br/>
        <b>IMU 后退</b><br/>
        <sub>960×540 · 15.3 s · 29 fps</sub>
      </td>
    </tr>
  </table>
</div>

IMU 姿态 → 关节目标的换算链路在 [bruce_signals.py](scripts/data/bruce/bruce_signals.py) 中实现：比力按 `Rᵀ(a_world + [0,0,g])` 由加速度计真值反算，再叠加零偏与噪声模型；这与仿真采集使用的是同一套口径。

---

## 仿真：越障采集

> 本节是**历史的数据采集线**（以 PPO/基座辅助为主，产出的 HDF5 给 H-JEPA 训练用）。上一节的**模型规划越障线**（LIP+QP+WBC，5 cm 完整越障）是另一条独立链路：它不用训练出来的策略，而是现场解算轨迹并逐帧做物理复核。两者的成功口径**不可合并解释**。

<div align="center">
  <a href="BRUCE分场景视频/基座辅助_8cm障碍.mp4">
    <img src="assets/videos/sim_stepover_8cm.jpg" width="640" alt="Genesis 仿真 8 cm 越障场景"/>
  </a>
  <br/>
  <em>8 cm 障碍越障（基座辅助，参考轨迹，非自主成功示范）</em>
</div>

`BRUCE分场景视频/` 下另有 4 cm / 6 cm / 8 cm 障碍与 10 cm 台阶、两种控制模式的完整视频：

| 视频 | 控制模式 | 说明 |
|---|---|---|
| `基座辅助_*.mp4` | `assisted` | 驱动浮动基座，适用于参考动作与采集接口演示 |
| `自由基座先导_*.mp4` | `joint_only` | 仅腿关节执行，先导测试，**不计入正式数据集** |

两种模式的语义**不可合并解释**：前者不代表实物可执行控制，后者才是实物口径。

### 快速开始

```bash
# 环境：Genesis 用 nudt，H-JEPA 检查用 hjepa
export PYOPENGL_PLATFORM=egl        # 无显示器环境

# 采集 50 集越障数据
~/miniconda3/envs/nudt/bin/python scripts/data/bruce/collect_bruce.py \
  --config scripts/data/bruce/config/bruce_stepover.yaml \
  --episodes 50 --out bruce_stepover_50

# 质检（110 项检查：结构 108 + 物理一致性 2，另有逐场景统计）
~/miniconda3/envs/hjepa/bin/python scripts/data/bruce/check_dataset.py \
  --dataset bruce_stepover_50

# 静态图表
~/miniconda3/envs/hjepa/bin/python scripts/data/bruce/make_figures.py \
  --dataset bruce_stepover_50

# 验证能被 H-JEPA 直接读取
~/miniconda3/envs/hjepa/bin/python scripts/data/bruce/verify_hjepa_read.py \
  --dataset bruce_stepover_50
```

一键脚本：

```bash
bash BRUCE仿真命令.sh help      # 查看全部子命令
bash BRUCE仿真命令.sh play       # 打开站立复核视频
bash BRUCE仿真命令.sh compare    # 打开仿真对比视频
bash BRUCE仿真命令.sh crossings  # 采集六种高度的越障尝试
```

### 采集结果

最近一批 50 集，17 500 帧 @ 100 Hz：

| 场景 | 集数 | 轨迹判据通过率 | 净空中位数 | 最小净空 | 踢箱 | 摔倒 |
|---|---|---|---|---|---|---|
| `box_04` | 13 | 53.8 % | 0.8 mm | −35.3 mm | 4 | 0 |
| `box_06` | 13 | 61.5 % | 8.7 mm | −55.3 mm | 5 | 0 |
| `box_08` | 12 | 66.7 % | 40.9 mm | −75.4 mm | 3 | 0 |
| `step_10` | 12 | 100 % | 5.0 mm | +3.8 mm | 0 | 0 |
| **合计** | **50** | **70.0 %** | **5.0 mm** | **−75.4 mm** | **12** | **0** |

<div align="center">
  <img src="scripts/data/bruce/figures/dataset_stats.png" width="900" alt="逐场景轨迹判据通过率、净空分布、抬脚余量与净空的关系、逐集基座位移"/>
  <br/>
  <em>由 <code>make_figures.py</code> 从 <code>bruce_stepover_50.h5</code> 生成</em>
</div>

「轨迹判据通过率」是历史轨迹判据（净空 + 未踢箱 + 未摔倒），**不是自主成功**；同一批数据的自主成功数为 **0**（无任何一集同时满足关节力矩、基座未驱动、网格净空与落地稳定四项）。质检脚本把这两件事分开报告，退出码只反映采集结构是否合法。

关键规律：**抬脚余量 5 mm 时净空在 0 附近反复横跳（19 集里 9 集触箱），45 mm 时 14 集全为正，80 mm 时又偶发负净空**（抬脚过快导致 PD 控制滞后、撞到箱棱）。这说明越障成败对抬脚高度极其敏感，`lift_extra` 必须作为训练/评估时的显式条件。

另一个必须点明的落差：这批数据记录的腿关节**真值**控制力矩峰值达 40.0 N·m（左膝俯仰），有 1.6 % 的关节力矩样本超过 BRUCE-OP 硬件的 `TORQUE_MAX = 10.5 N·m`；而数据集里的 `joint_torque_est` 列按实物链路饱和在 ±10.5 N·m，**看不出这个超限**。即当前这批越障轨迹在关节出力上还不能直接下放实机。

### 采集管线

| 文件 | 职责 |
|---|---|
| [collect_bruce.py](scripts/data/bruce/collect_bruce.py) | 回合主循环：复位 → warm-up → 轨迹插值 → 100 Hz 记录 → 净空/踢箱/摔倒判定 |
| [bruce_env.py](scripts/data/bruce/bruce_env.py) | Genesis 场景封装：机器人/障碍构建、接触归属、足底力、踝关节坐标系 |
| [bruce_signals.py](scripts/data/bruce/bruce_signals.py) | 信号保真：列分类、力矩估计量化链、IMU 零偏模型 |
| [bruce_stepover.yaml](scripts/data/bruce/config/bruce_stepover.yaml) | 场景集合、DR 范围、输出布局 |
| [check_dataset.py](scripts/data/bruce/check_dataset.py) | 110 项检查（结构 108 + 物理一致性 2）+ 逐场景统计 |
| [make_figures.py](scripts/data/bruce/make_figures.py) | 静态图：轨迹 XZ、时序、数据集统计 |
| [verify_hjepa_read.py](scripts/data/bruce/verify_hjepa_read.py) | 经 `HDF5Dataset` 验证读入，检查无 `sim_*` 泄漏 |

**信号保真口径**（对齐 BRUCE-OP 实物链路）：

- `action` 为 10 维腿关节位置目标，右腿后左腿，每腿顺序为 yaw、pitch、roll、knee、ankle。
- 力矩估计链：真实力矩 → ÷0.35 得电流 → 电流按 0.0333 A/LSB 量化 → ×0.35 → 每关节固定 ±5 % 增益误差 → 饱和于 ±10.5 N·m。
- IMU 比力由加速度计真值经 `Rᵀ(a_world + [0,0,g])` 反算，配零偏与一阶滤波（w = 0.90）。
- 足底 4 路布尔顺序为 `[R_TOE, R_HEEL, L_TOE, L_HEEL]`。

字段按可信度分三类，`est_*` 为真值加噪声、`sim_*` 为仿真质检真值，**默认读取白名单排除**，不会被当作实机测量：

```
REAL_COLUMNS     # 有实物链路依据的仿真传感器代理
DERIVED_COLUMNS  # 由实机链路推导
SIM_COLUMNS      # 仿真真值
```

### 净空判据

与实机复核同款，几何量取自 URDF：

```
x_lo    = box_cx - hx - TOE(0.056)
x_hi    = box_cx + hx + HEEL(0.0385)
top     = h
clearance = min(ankle_z - SOLE(0.025) - top)
```

踢箱判据为位移 > 0.02 m 或 z 下沉 > 0.01 m；摔倒判据为 `min_base_z < 0.30`。

---

## 实机：横移诊断

`output/orange_approach_20261115/` 是 Khadas 侧的 BRUCE-OP 工具链：

| 文件 | 职责 |
|---|---|
| [run_lateral_bout.py](output/orange_approach_20261115/run_lateral_bout.py) | 有界横移试验的**观察 + 请求**客户端 |
| [lateral_feedback_health.py](output/orange_approach_20261115/lateral_feedback_health.py) | 反馈健康检查（电机码、时延、姿态矩阵、电压） |
| [lateral_tuning_trial.py](output/orange_approach_20261115/lateral_tuning_trial.py) | 横向偏置临时改写与安全回滚 |
| [stationary_sidestep_test.py](output/orange_approach_20261115/stationary_sidestep_test.py) | 站立监督者（唯一执行者） |

设计要点是**单一执行者原则**：本仓库的横移脚本只读共享内存、并在门禁通过后写一份 `step-request.json`，**从不打开电机接口**；实际动作全部由常驻监督者执行。

发请求前需同时满足：健康检查全绿 + 倾角 < 5° + 相位为 `holding_balance` + 状态 3 s 内新鲜 + 双脚都有触地，且**连续成立 3 秒**。观测期若倾角 > 8° 则写入 `operator-stop` 中止。

> 实机链路与仿真采集是两套独立口径，不可互相替代：仿真的力矩估计尚未经实机标定，实机横移的真实位移也需现场观察确认。

---

## 世界模型：H-JEPA

H-JEPA 学习分层的动作条件 JEPA 世界模型，每一层在各自的潜空间中预测更远的未来；规划时自顶向下逐级把预测转化为子目标。

在本仓库中，H-JEPA 承担三件事：

1. **数据契约** —— [stable_worldmodel/world.py](stable_worldmodel/world.py) 定义 HDF5 布局（`ep_offset` / `ep_len` / `ep_idx`、分块与 Blosc 压缩规则、SWMR 写入），Bruce 采集器严格复刻该契约。
2. **训练与规划** —— `h_jepa/` 下是模型与规划器实现，覆盖 AntMaze、FourRoom Distractors、OGBench Cube、Push-T 和 DROID 离线规划。
3. **读入验证** —— [verify_hjepa_read.py](scripts/data/bruce/verify_hjepa_read.py) 确认 Bruce 产出的数据集能经 `stable_worldmodel.data.dataset.HDF5Dataset` 正常读入，窗口数与 proprio 维度正确，且无 `sim_*` 列泄漏。

<a id="1-installation"></a>

### 安装

```bash
conda create -n hjepa python=3.11.13 && conda activate hjepa
pip install -e ".[train,env]" --extra-index-url https://download.pytorch.org/whl/cu128
export HJEPA_HOME=/path/to/data
```

模型与规划器配置见 [h_jepa/ARCHITECTURE.md](h_jepa/ARCHITECTURE.md) 与 `h_jepa/config/{train,eval}/`。

### 上游论文复现

以下小节保留 H-JEPA 原仓库的复现入口，指向 `docs/RESULTS.md` 中的论文参考值（**这些是论文报告值，不是本仓库的新测量结果**）。

#### 3.5) Depth comparison (Figure 6)

先完成 [训练](#安装)或下载预训练 checkpoint，并准备评估任务。训练时会自动跑该评估；要评估已保存的 checkpoint：

```bash
h_jepa/scripts/eval_depth.sh
```

结果写在 checkpoint 旁的 `eval_<planner>/metrics.yaml`。脚本支持 `ENVS` 与 `SEEDS` 过滤。参考值见 [docs/RESULTS.md](docs/RESULTS.md#depth-comparison-figure-6)。

#### 3.6) Cost ladder (Tables 1 and 9)

```bash
h_jepa/scripts/eval_cost_ladder.sh
```

结果写在 `eval_flat/metrics.yaml`（native L1）与 `eval_l<k>_project/metrics.yaml`（level-k cost）。参考值见 [docs/RESULTS.md](docs/RESULTS.md#cost-ladder-tables-1-and-9)。

#### 4.4) Planning evaluation

DROID 离线规划评估：

```bash
h_jepa/scripts/eval_droid.sh
```

结果写在 `eval_{flat,l2}/plan_seed<ps>/eval.csv`。参考值见 [docs/RESULTS.md](docs/RESULTS.md#droid-planning-figure-9b)。

---

## 仓库结构

```
bruce&H-JEPA in World Model/
├── scripts/data/bruce/        # Genesis 越障采集、信号保真、质检、绘图
│   │                          # + 模型规划越障：LIP/QP 规划、WBC、噪声模型
│   └── config/bruce_stepover.yaml
├── scripts/data/split_cube.py # LeWM cube 数据集切分
├── h_jepa/                    # H-JEPA 训练与规划代码
├── stable_worldmodel/         # 世界模型基座与 HDF5 数据契约
├── output/                    # 各轮仿真与实机产出（视频、数据集、报告）
│   └── crossing_noarm_ppo_verified_20261126/
│       └── delivery_5cm_success_20261126/   # 5 cm 越障成功录像 + 数据 + 记录
├── assets/videos/             # README 用视频与封面
├── assets/figures/            # README 用静态图（轨迹 / 力矩 / 转速）
├── BRUCE-OP-main/             # BRUCE-OP 上游代码
│   └── Simulation/models/bruce/urdf/bruce_no_arms.urdf   # 拆臂模型
├── BRUCE仿真命令.sh            # 仿真一键脚本
├── BRUCE仿真说明.md            # 物理修正与验证说明
└── BRUCE越障_接续记录.txt       # 越障任务的保存/接续记录
```

---

## 已知限制

- **5 cm 越障的可靠性尚未达标**：理想反馈 1/1、仅传感器噪声 1/4、电机+传感器噪声 1/8、再加 5 ms 反馈延迟 **0/4**。失败模式集中在**换脚时的横向失稳**。当前**不能**声称"大概率能迁移到真机"。
- **噪声与延迟是工程假设，不是实测**：扰动幅度、融合状态误差近似均未经本机标定；"给融合状态加噪"不等于验证了真机状态估计器。
- **仿真的越障成功不等于实物可执行**：`assisted` 模式驱动浮动基座，仅作参考；`joint_only` 才是实物口径，且当前 8 cm 越障仍未通过自主验证。
- **关节出力超出硬件上限**：50 集中腿关节真值控制力矩峰值 40.0 N·m，1.6 % 的样本超过 `TORQUE_MAX = 10.5 N·m`，这批轨迹尚不能直接下放实机。
- **自主成功数为 0**：历史 `success` 标记只是轨迹判据（净空 + 未踢箱 + 未摔倒），不构成自主越障成功。
- **噪声与量化参数未经实机标定**：力矩换算依赖 `IQ2TORQUE = 0.35` 与 ±5 % 增益误差假设。
- **落脚点是开环规划的**：5 cm 方案只实现了第一脚的有限落点反馈修正，尚未做完整的在线落脚调整与步时协调。
- **质量/惯量/摩擦/间隙未实测**：URDF 参数取自 CAD 名义值；执行器是保守近似模型，不是辨识出的硬件动力学。
- **大体积训练产物未入库**：`output/**` 下的 `.pt` / `.npz` 训练检查点与 rollout dump（914 个文件、约 1.1 GB）不入库，可用 `scripts/data/bruce` 的训练脚本重新生成；同批次的代码、JSON 报告、HDF5 与 MP4 均已入库（见 `.gitignore`）。
- **两个 139 MB 的 checkpoint 未入库**：超过 GitHub 单文件 100 MB 上限，保留在本地（见 `.gitignore`）。
- **实机闭环尚未完成**：`output/orange_approach_20261115/` 记录的硬件侧因传感器时延问题停机，电机保持关闭使能。本轮 5 cm 越障**全程未连接真机**，未向任何电机下发指令。

---

## 致谢与引用

本仓库的上游是 **H-JEPA**，其论文与代码版权归原作者所有：

```bibtex
@article{zhang2026hjepa,
  title   = {{H-JEPA}: End-to-End Learning of Hierarchical World Models for Visual Planning},
  author  = {Zhang, Wancong and Terver, Basile and Rabbat, Mike and LeCun, Yann and Balestriero, Randall},
  journal = {arXiv preprint arXiv:2610.06805},
  year    = {2026}
}
```

- H-JEPA: https://github.com/kevinghst/H-JEPA
- LeWM: https://github.com/lucas-maes/le-wm
- stable-worldmodel: https://github.com/galilai-group/stable-worldmodel
- Genesis: https://github.com/Genesis-Embodied-AI/Genesis
- BRUCE-OP（实机工具链与机器人资料）: https://github.com/Westwood-Robotics/BRUCE-OP
- 越障控制器架构参考：*Implementation of a Robust Dynamic Walking Controller on a Miniature Bipedal Robot with Proprioceptive Actuation*（DCM/质心预览 + 全身控制）

本仓库新增的 BRUCE 人形机器人采集与诊断代码，遵循 MIT 协议（见 [LICENSE](LICENSE)）。

---

# 2026-12 新进展（追加章节）

> 本节是 2026-12-04 / 12-05 两轮工作的结果，追加在原有章节之后，前面内容未作改动。
> 全程**未连接真机、未使能电机**，所有结论都来自 Genesis 物理仿真。

## 1. 越障算法修复：4 cm 障碍完整越障并自主回稳

障碍几何：**宽 50 cm (y) × 厚 5 cm (x) × 高 4 cm (z)**，近侧面 x = 0.08 m，远侧面 x = 0.13 m。

严格判据（`strict_success_definition`）：双脚**整个足底碰撞几何**越过 x > 0.135 m、基座越过、全程无障碍接触、无侧向绕行、双脚触地且姿态直立速度低并**连续保持 3 s**、复位后不再写根位姿或支撑。

| 阶段 | 严格成功 / 候选 | 记录 |
|---|---|---|
| 修复前 | **0 / 13** | [`summary_first13.json`](output/bruce_native_crossing_4h5d_20261128/summary_first13.json) |
| 修复后 | **5 / 28** | [`summary.json`](output/bruce_native_crossing_4h5d_20261128/summary.json) |

修复后的两次独立复现（**同一 seed 下确定性重放，不是新的独立样本**）：

| 条件 | seed | 复现回合 | 结果 |
|---|---|---|---|
| 标称 | 9101 | `dcm_direct_03` / `dcm_video_01` / `dcm_video_02` | 3/3 严格成功 |
| 合成传感器 + 电机噪声 + 自适应前后落脚 | 9102 | `adaptive_x_noise_02` / `noise_video_01` | 2/2 严格成功 |

<div align="center">
  <table>
    <tr>
      <td align="center">
        <a href="output/bruce_native_crossing_4h5d_20261128/dcm_video_01/execution.mp4">
          <img src="output/bruce_hjepa_thesis_20261204/figures/successful_4cm_sequence.png" width="330" alt="4 cm 障碍完整越障序列"/>
        </a>
        <br/>
        <b>4 cm 完整越障（标称）</b><br/>
        <sub>seed 9101 · 严格判据 3/3</sub>
      </td>
      <td align="center">
        <a href="output/bruce_native_crossing_4h5d_20261128/noise_video_01/execution.mp4">
          <img src="output/bruce_hjepa_thesis_20261204/figures/successful_4cm_physics.png" width="330" alt="4 cm 障碍含噪声完整越障物理量"/>
        </a>
        <br/>
        <b>4 cm 完整越障（含噪声）</b><br/>
        <sub>seed 9102 · 严格判据 2/2</sub>
      </td>
      <td align="center">
        <a href="output/bruce_sim_hw_conditions_4cm_20261127/success_reference/success.mp4">
          <img src="output/bruce_hjepa_thesis_20261204/figures/factorial_shape_success.png" width="330" alt="4 cm 障碍独立复现成功录像"/>
        </a>
        <br/>
        <b>4 cm 独立复现</b><br/>
        <sub>冻结代码逐帧一致复现</sub>
      </td>
    </tr>
  </table>
</div>

> **口径**：上表是**调过的配置在固定 seed 下的确定性复现**，不是随机成功率估计（记录原文：`tuned configurations and deterministic reproductions, not a random success-rate estimate`）。本轮 `hardware_actuated: false`、`deployment_qualified: false`。

### 关键改动：落脚点从"全局横向范围"改为"相对支撑脚的间距约束"

修复前，落脚横向目标按固定全局范围给定；修复后，第一脚保留足以转移到第二脚的 DCM 偏置，第二脚再捕获剩余动量。对照实验在**同一进程环境、同一初始条件**下比较 `baseline` 与 `support_relative`（[记录](output/bruce_hjepa_thesis_20261204/support_relative_confirmation_v1/summary.json)）：

| 障碍族 | baseline | support_relative |
|---|---|---|
| low_arch（4 seed） | 3 / 4 | **4 / 4** |
| opposed_wedges（4 seed） | 1 / 4 | **2 / 4** |
| **合计** | **4 / 8** | **6 / 8** |

对照录像（低拱与对顶楔形各留了 baseline / support_relative 成对样本）：

| 条件 | 录像 |
|---|---|
| low_arch seed 45001 | [baseline](output/bruce_hjepa_thesis_20261204/support_relative_confirmation_v1/low_arch_narrow_s45001_baseline/execution.mp4) / [support_relative](output/bruce_hjepa_thesis_20261204/support_relative_confirmation_v1/low_arch_narrow_s45001_support_relative/execution.mp4) |
| low_arch seed 45003 | [baseline](output/bruce_hjepa_thesis_20261204/support_relative_confirmation_v1/low_arch_narrow_s45003_baseline/execution.mp4) / [support_relative](output/bruce_hjepa_thesis_20261204/support_relative_confirmation_v1/low_arch_narrow_s45003_support_relative/execution.mp4) |
| opposed_wedges seed 45003 | [baseline](output/bruce_hjepa_thesis_20261204/support_relative_confirmation_v1/opposed_wedges_narrow_s45003_baseline/execution.mp4) / [support_relative](output/bruce_hjepa_thesis_20261204/support_relative_confirmation_v1/opposed_wedges_narrow_s45003_support_relative/execution.mp4) |

对照条件：障碍 4 cm 高 / 5 cm 厚 / 50 cm 宽，`mass_scale` 1.06，摩擦 0.8，传感器与电机噪声缩放各 0.25。

### 第二批新噪声对照：支撑脚反馈 + 竖直收尾（2026-12-05 最新）

在第一批 45001..4 之后又跑了一批**全新噪声种子 46001..4**，仍是 low_arch / opposed_wedges 两种已研究过的窄形状，三种控制器各 8 次，共 24 次（[statistics.json](output/bruce_hjepa_thesis_20261204/support_relative_handoff_confirmation_v1/statistics.json)、[summary.json](output/bruce_hjepa_thesis_20261204/support_relative_handoff_confirmation_v1/summary.json)）：

| 控制器 | 严格成功 | 对原方案配对结果 |
|---|---|---|
| baseline（原方案） | 7 / 8 | — |
| 仅支撑脚相对反馈 | 7 / 8 | 赢 1 输 1 |
| **支撑脚相对反馈 + 规划高度竖直收尾（组合）** | **8 / 8** | **赢 1 输 0** |

21 / 24 成功；low_arch 11/12、opposed_wedges 11/12；4 个独立噪声簇。改动只涉及第二次单支撑时前向 COM 反馈参考的坐标，以及落地后竖直参考改为已有的 `planned_hold`（期望竖直速度置零）——**不改变物理状态、不施加外部支撑**，全部根控制力仍为 0。

<div align="center">
  <table>
    <tr>
      <td align="center">
        <a href="output/bruce_hjepa_thesis_20261204/support_relative_handoff_confirmation_v1/media/wedges_s46001_three_controller_comparison.mp4">
          <img src="output/bruce_hjepa_thesis_20261204/support_relative_handoff_confirmation_v1/media/control_comparison.png" width="330" alt="三控制器对照录像"/>
        </a>
        <br/>
        <b>楔形 seed 46001 · 三控制器对照</b><br/>
        <sub>原方案成功 / 仅支撑修正失败 / 组合成功</sub>
      </td>
      <td align="center">
        <a href="output/bruce_hjepa_thesis_20261204/support_relative_confirmation_v1/media/low_arch_s45002_control_comparison.mp4">
          <img src="output/bruce_hjepa_thesis_20261204/support_relative_confirmation_v1/media/control_comparison.png" width="330" alt="低拱 seed 45002 支撑脚对照"/>
        </a>
        <br/>
        <b>低拱 seed 45002 · 支撑脚对照</b><br/>
        <sub>选定改善案例，失败回合保留原样</sub>
      </td>
    </tr>
  </table>
</div>

**必须说清的边界**：

- 样本极小（每方法 8 次、4 个独立噪声簇），`statistically_established_superiority` 字段明确为 **false**；**没有**推广为默认控制器，旧默认源码哈希未变。
- 形状是**已研究过的** low_arch / opposed_wedges（物理宽 10 cm、侧偏 13.5 cm、厚 5 cm、高 4 cm），**不是未见形状测试，也不是 50 cm 宽梁的侧向绕行验证**。
- 同种子下不同形状的结果相关，不能按 24 次当 24 个独立场景。
- RGB 存档中有极少数像素 1 个灰度级的差异，严格的"全模态逐像素相等"检查**没有通过**；实际控制输入（深度、传感器、状态、指令）的前缀逐项一致。该规则控制器 `observe` 为 no-op、不读 RGB，**不得**用它声称视觉 JEPA 对照等价。
- 这是**底层控制器的解析改进，不是 H-JEPA 的学习收益**。

完整记录：[支撑参考修正与落地回稳_20261205.txt](output/bruce_hjepa_thesis_20261204/支撑参考修正与落地回稳_20261205.txt)、[当前工作总览](output/bruce_hjepa_thesis_20261204/当前工作总览_20261205.txt)。

## 2. H-JEPA 世界模型：三层残差预测头

代码改动：[h_jepa/models/jepa.py](h_jepa/models/jepa.py) 新增 `ResidualPredictor`（零初始化，初始等价于 persistence）；训练配置 [`bruce_hjepa_l3.yaml`](h_jepa/config/train/bruce_hjepa_l3.yaml)。

两轮实验的规模（[第一轮](output/bruce_hjepa_20261204/current_status.json) / [第二轮](output/bruce_hjepa_paired_20261204/current_status.json)）：

| 轮次 | 新增 episode | 合并后 | 划分 |
|---|---|---|---|
| 第一轮 | 8（6 成功 / 2 失败） | 13 episode / 4640 帧 | train 7 / val 4 / test 2，按整条独立 episode 划分 |
| 第二轮（配对） | 16 条分支（5 成功 / 11 失败），来自 **4 个共同初始条件** | **29 轨迹 / 8980 帧 / 14 成功 / 15 失败** | train 15（7/8，4719 帧）/ val 8（4/4，2393 帧）/ test 6（3/3，1868 帧） |

> 配对分支的 16 条只对应 **4 个独立起始条件**（每条件 4 个分支：正常净空 / 低净空 / 短落点 / 更高更远落点），不能按 16 个独立环境计成功率。前 2 秒观测、估计位置与电机指令逐元素相同（[`paired_prefix_audit.json`](output/bruce_hjepa_paired_20261204/paired_prefix_audit.json)）。

两个模型各训练 40 epoch，4419 训练 clip / 2233 验证 clip，span 21 帧，三层时间尺度 0.02 / 0.04 / 0.08 s：

| 指标（最终验证集） | absolute（1,479,907 参数） | residual（1,509,607 参数） |
|---|---|---|
| level1 真动作 MSE ÷ persistence | 3.146 → **0.656** | 1.000 → **0.134** |
| level1 真动作 MSE ÷ **打乱动作** | 1.000 → **3.52** | 1.000 → **4.81** |
| level2 真动作 MSE ÷ persistence | 106.00 → **0.248** | 1.000 → **0.054** |
| level2 真动作 MSE ÷ **打乱动作** | 1.000 → **6.91** | 1.000 → **11.28** |
| level3 真动作 MSE ÷ persistence | 66.10 → **0.184** | 1.000 → **0.063** |
| level3 真动作 MSE ÷ **打乱动作** | 1.000 → **5.72** | 1.000 → **8.98** |

**怎么读这张表**：`真动作 MSE ÷ 打乱动作` 初始为 **1.0**，意味着模型输出与"拿乱序动作去预测"完全等价——也就是完全没有学到动作条件；训练后 residual 达到 **4.8 / 11.3 / 9.0**，说明预测明显依赖真实动作序列。`÷ persistence` 从 >1 降到 <1，表示预测比"原样保持上一帧"更好。验证集选择（只用验证集预测，不用测试集观测或分数）选中 **residual**，其 rollout RMSE 为基座 x 8.4 mm、倾角 0.575°、足端 X 6.0–6.6 mm。

完整记录：[`absolute_experiment/l3_seed42/training_summary.json`](output/bruce_hjepa_paired_20261204/absolute_experiment/l3_seed42/training_summary.json)、[`residual_experiment/l3_seed42/training_summary.json`](output/bruce_hjepa_paired_20261204/residual_experiment/l3_seed42/training_summary.json)、[选型结果](output/bruce_hjepa_paired_20261204/model_selection.json)。

![配对实验结果](output/bruce_hjepa_paired_20261204/results.png)

## 3. 首次让世界模型在线选参数，并真正跑完物理闭环

实验：[`output/bruce_hjepa_unseen_20261204/`](output/bruce_hjepa_unseen_20261204/)，冻结 checkpoint `residual_experiment/l3_seed42/last.pt`（sha256 `598f97be…`），**不训练**。

流程：仿真时钟 2.98 s 读取当前 + 过去 9 帧 RGB 与因果状态估计 → 在线生成 3 个抬脚净空候选（1 mm / 2 cm / 4 cm）→ H-JEPA 对候选打分 → **选中候选实际下发执行**。障碍尺寸由外部给定，训练时只见过 4 cm 高的几何。

| 条件 | 方法 | 结果 | 用时 | 峰值转速 |
|---|---|---|---|---|
| 4.5 cm × 6 cm，seed 9501 | fixed | ✅ 成功 | 8.80 s | 7.52 rad/s |
| 4.5 cm × 6 cm，seed 9501 | **hjepa** | ✅ 成功 | 8.80 s | 8.94 rad/s |
| 5.5 cm × 6 cm，seed 9502 | fixed | ❌ `actuator_guard` | 4.80 s | 10.803 rad/s |
| 5.5 cm × 6 cm，seed 9502 | **hjepa** | ❌ `actuator_guard` | 4.80 s | 10.803 rad/s |

<div align="center">
  <table>
    <tr>
      <td align="center">
        <a href="output/bruce_hjepa_unseen_20261204/h45_d60_s9501_hjepa/execution.mp4">
          <img src="output/bruce_hjepa_unseen_20261204/comparison.png" width="330" alt="未见障碍 H-JEPA 在线选参数闭环"/>
        </a>
        <br/>
        <b>4.5 cm 未见障碍 · H-JEPA 闭环</b><br/>
        <sub>模型选参数 → 实际执行 → 越障成功</sub>
      </td>
      <td align="center">
        <a href="output/bruce_hjepa_unseen_20261204/h45_d60_s9501_fixed/execution.mp4">
          <img src="output/bruce_hjepa_unseen_20261204/online_forecast.png" width="330" alt="未见障碍 fixed 对照"/>
        </a>
        <br/>
        <b>4.5 cm 未见障碍 · fixed 对照</b><br/>
        <sub>固定 2 cm 净空 · 越障成功</sub>
      </td>
    </tr>
  </table>
</div>

**必须说清的两点**：

1. 4.5 cm 上 fixed 与 hjepa **都成功**，两条轨迹哈希不同，说明模型选出的动作确实被执行了；但这**不能**证明 H-JEPA 比固定方案更好——每个条件只有一次尝试。
2. 5.5 cm 上两者**都失败**，失败发生在双支撑回稳阶段，峰值转速 10.803 rad/s 触发 10 rad/s 保护；两条轨迹哈希**完全相同**，所以这只是**一个**独立失败样本，不能算成两次。

完整记录：[`report.json`](output/bruce_hjepa_unseen_20261204/report.json)、[`本轮说明.txt`](output/bruce_hjepa_unseen_20261204/本轮说明.txt)、[接入说明](docs/BRUCE_HJEPA接入说明.txt)。

## 4. 本轮数据集

| 数据集 | 规模 | 说明 |
|---|---|---|
| [`unseen_physics_4.h5`](output/bruce_hjepa_unseen_20261204/dataset/unseen_physics_4.h5) | 57.7 MB | 未见障碍闭环回合，**已入库** |
| `native_crossing_29.h5` | 379 MB | H-JEPA 训练主数据集，**超过 GitHub 单文件 100 MB 硬限制，未入库** |
| `current_controller_box_60.h5` | 564 MB | 60 条 / 25 成功 35 失败 / 20546 帧，未入库 |
| `evaluation_fresh_shapes_225.h5` | 2038 MB | 未入库 |
| `evaluation_support_relative_handoff_confirmation_v1.h5` | 228 MB | 支撑脚/收尾三控制器对照 24 回合 / 8471 帧，未入库（[数据卡片](output/bruce_hjepa_thesis_20261204/dataset/evaluation_support_relative_handoff_confirmation_v1.json)） |
| `attempts_visual_v1.h5` | — | 29 个 RGB episode / 6 成功 23 失败 / 3504 帧，未入库 |

入库的 HDF5 已用本仓库 `HDF5Dataset` 实际读取验证（`pixels` / `action` / `proprio` 三键，action 300 维、proprio 32 维），见 [`hjepa_reader_check.json`](output/bruce_native_crossing_4h5d_20261128/hjepa_reader_check_full.json)。

未入库的大文件可以由 `scripts/data/bruce/` 下的采集脚本重新生成；`.gitignore` 中列出了全部排除规则与原因。

## 5. 诚实记录：负面结果与边界

这一节和上面的成果同等重要。

### 学习读出目前没有胜过基线

最新一轮对照（8 个父条件，2026-12-05）：

| 方法 | 成功 |
|---|---|
| 高度规则 | 2 / 8 |
| H 短时 MPC | 2 / 8 |
| H 长时 MPC | 2 / 8 |
| flat 长时 MPC | 1 / 8 |
| **深度几何自动选绕行（强基线，不用学习模型）** | **5 / 8**（低拱 3/4，楔形 2/4） |

H 长时 76 次与 flat 长时 73 次全部实际使用了 0.96 s 预测，**没有**短时或无模型退回。**所有模型仍然一律选择绕行**，没有证明依场景切换策略的收益；H 长时相对高度规则、相对 H 短时都是各赢 1 输 1，**没有总体分层优势**。强几何基线的 5/8 明确**不计为 H-JEPA 收益**。

诊断：8 条零偏置选中绕行轨迹的 0.96 s 右足前/后缘 X 平均逐轨迹 RMSE 约 **4 cm**，基座 X 约 **3.4 cm**，接触二值准确率约 **93.75%**。足端预测误差量级已接近 5 cm 厚障碍，不足以支撑可靠的落地风险排序——**短时抬脚可预测，不等于能预判完整回稳**。

### 其他未解决问题

- 整机质量 +5%、摩擦 0.7 的工况仍失败；不能声称质量鲁棒性。
- 50 cm 宽**居中**梁的侧向绕行、8 cm 障碍仍未解决。
- 长时读出曾产生**虚假误差**：原 0.96 s 线性探针外推出不可能的倾角，制造了"分层反而更差"的假象；已如实标注并保留原报告。
- 累计 **957** 条去重源执行、475 成功 / 482 失败（截至 2026-12-05 20:53 的最新清单，[research_inventory.json](output/bruce_hjepa_thesis_20261204/research_inventory.json)）。失败样本全部保留；配对分支与重复执行**不是**同数量的独立场景。

### 真机状态：完整越障仍是 0 次

所有真机目录都写明 `hardware_crossing_completed: false` / `deployment_qualified: false`。已完成的是：

- 11-28 三次**原生控制器小步前进**（抬脚 0.03 m、前向 0.08 m/s、2.5 s），双脚支撑返回被检出，10 个电机 OFF 核实为 `[0,128]`；
- 11-27 板端 CPU 复算与仿真**逐项一致**（最大力矩误差 5.79e-5 N·m）、被动传感器链路 2000 周期通过。

11-27 的 4 cm 真机尝试**未完成**：低姿态初始化在真机上站不住被中止。量化差异：机身高度差 **41.0 mm**、膝关节弯曲差 **26.97°**；并查出实机 0.0.5 与官方 0.0.7 运动学不一致（足端目标 z = −0.40 vs −0.44），官方明确 ≤ 0.0.5 需重标定（尤其电机 1 与 6）。详见 [`bruce_deploy_4cm_20261127/官方资料核对与本轮结论.txt`](output/bruce_deploy_4cm_20261127/官方资料核对与本轮结论.txt)。

环境侧：GPU 驱动 580.178.04 与用户态库 580.196.07 不匹配，本轮通过工作目录下的私有计算库绕过，**系统驱动未改动**。

## 6. 本轮新增内容与复现

### 代码

- **314 个新脚本**：`scripts/bruce_*.py`（研究管线、消融、评估、报告）与 `scripts/data/bruce/*.py`（原生越障全链路、DCM 落脚点、在线净空候选、IMU/惯性估计、深度障碍图、可观测性检查等）。
- **模型改动**：[`h_jepa/models/jepa.py`](h_jepa/models/jepa.py) 新增残差预测头；[`h_jepa/hjepa_utils.py`](h_jepa/hjepa_utils.py) 配套改动；新增训练配置 [`h_jepa/config/train/bruce_hjepa_l3.yaml`](h_jepa/config/train/bruce_hjepa_l3.yaml)。
- **3 篇说明文档**：[接入说明](docs/BRUCE_HJEPA接入说明.txt)、[配对改进说明](docs/BRUCE_HJEPA配对改进说明.txt)、[未见障碍首轮实测说明](docs/BRUCE_HJEPA未见障碍首轮实测说明.txt)。

### 复现入口

```bash
# 越障控制与采集
python3 scripts/data/bruce/run_model_crossing.py --help
python3 scripts/data/bruce/crossing_cli.py --help

# H-JEPA 训练 / 评估 / 在线闭环
python3 scripts/bruce_hjepa.py --help
python3 scripts/bruce_hjepa_unseen.py --help
python3 scripts/bruce_hjepa_unseen_report.py --help
python3 scripts/bruce_hjepa_paired_eval.py --help

# 消融与诊断
python3 scripts/bruce_effort_ablation.py --help
python3 scripts/bruce_landing_choice_ablation.py --help
python3 scripts/bruce_canonical_skill_ablation.py --help

# 研究总状态
python3 scripts/bruce_research_cli.py status

# 支撑脚参考 / 落地回稳对照（第二批新噪声 46001..4）
python3 scripts/bruce_support_handoff_confirmation.py --help
python3 scripts/bruce_support_relative_report.py --stage handoff_confirmation
python3 scripts/bruce_support_followup_delivery.py
```

### 仓库中未收录的内容

本轮原始仿真产出共 108,014 个文件 / 24.1 GB，仓库只收录了代码、结论性 JSON、报告、图、关键录像与可读数据集。以下按类别排除（规则见 [`.gitignore`](.gitignore)）：每次运行保存的源码快照（74,769 份重复 `.py`，636 MB）、静态足底几何的重复副本（1,563 份完全相同的文件，约 1.2 GB）、超过 100 MB 的 HDF5 数据集（17.7 GB）、逐帧轨迹转储、编译/驱动二进制产物、日志与中间求解器 XML。上述内容均可由 `scripts/data/bruce/` 下的脚本重新生成。

