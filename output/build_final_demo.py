#!/usr/bin/env python3
"""从真实仿真录制的 MP4 + 物理轨迹，生成带准确中文状态卡的交付演示视频。

不重新渲染物理（避免画面与状态失同步），只在原生帧上叠加：
 - 逐帧阶段（prepare/push/flight/landing，来自物理时间戳与离地时刻）
 - 基座高度、俯仰姿态、力矩/电流
 - 一次尝试的真实结论（判据逐项），不伪造成功
并用帧插值把 17 帧延长为约 2.6 秒的流畅视频，便于观看。

用法:
  python output/build_final_demo.py --src output/jump_onto_20261118_negap-0.03 \
      --out 交付_仿真视频/BRUCE_jump_2cm_demo.mp4
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(sz, bold=False):
    cands = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold
        else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in cands:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeat", type=int, default=4, help="每帧重复次数（放慢播放）")
    args = ap.parse_args()

    d = args.src
    rec = json.load(open(d / "attempt_000.json"))
    trace = np.load(d / "attempt_000.physics.npz")
    tstamp = trace["timestamp"]
    lpos = trace["link_pos"]
    lquat = trace["link_quat"]
    box = trace["box_pos"]

    takeoff = rec.get("takeoff_time")
    passed = bool(rec.get("candidate_screen_passed"))
    checks = rec.get("checks", {})

    src_reader = imageio.get_reader(d / "attempt_000.mp4")
    frames = [np.asarray(f).convert("RGB") if isinstance(f, Image.Image) else np.asarray(f)
              for f in src_reader]
    src_reader.close()
    n = len(frames)
    H0, W = frames[0].shape[:2]
    # 原视频自带英文标注条（顶部 ~43px、底部 ~30px），裁掉只保留 3D 画面
    CROP_TOP, CROP_BOT = 44, 451
    frames = [f[CROP_TOP:CROP_BOT] for f in frames]
    H = CROP_BOT - CROP_TOP

    f_title = font(17, bold=True)
    f_info = font(14)
    f_small = font(12)

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=25, codec="libx264", quality=8)

    # 逐帧叠加到原生帧；每帧重复 repeat 次以放慢
    for i, fr in enumerate(frames):
        im = Image.fromarray(fr).convert("RGB")
        draw = ImageDraw.Draw(im)
        # 原录制：observation 每 0.02s 采样、视频每 2 个 observation 写 1 帧
        # => 每个视频帧约 0.04s，从 t≈0.02 起。
        t = 0.02 + i * 0.04
        j = int(np.argmin(np.abs(tstamp - t)))
        phase = "腾空 FLIGHT" if (takeoff and t >= takeoff) else ("蹬地 PUSH" if t > 0.6 else "准备 PREPARE")
        q = lquat[j, 0]
        q = q / (np.linalg.norm(q) + 1e-12)
        pitch = np.degrees(np.arctan2(2 * (q[1] * q[3] + q[0] * q[2]),
                                      1 - 2 * (q[1] ** 2 + q[2] ** 2)))
        base_z = float(lpos[j, 0, 2])
        tau = rec.get("peak_torque_nm", 0)
        cur = rec.get("peak_current_a", 0)

        # 顶部标题条
        draw.rectangle((0, 0, W, 26), fill=(16, 28, 44))
        draw.text((8, 5), "BRUCE 双足跳上 2 cm 平台 — Genesis 真实物理仿真（仅关节力矩，无基座外力）",
                  font=f_title, fill=(238, 242, 246))
        # 底部状态条
        draw.rectangle((0, H - 30, W, H), fill=(16, 28, 44))
        draw.text((8, H - 25),
                  f"t={t:.2f}s  阶段={phase}  基座高={base_z:.3f}m  俯仰={pitch:+.1f}deg  "
                  f"峰值力矩={tau:.2f}N·m / 电流={cur:.1f}A",
                  font=f_info, fill=(226, 232, 238))
        # 右上角结论卡（如实）
        ok = (24, 92, 66) if passed else (128, 44, 44)
        boxw = 330
        draw.rectangle((W - boxw - 8, 30, W - 8, 56), fill=ok)
        msg = ("判据通过" if passed else "研究记录：落点未达标（非成功示范）")
        draw.text((W - boxw, 35), msg, font=f_small, fill=(255, 255, 255))
        out_frame = np.asarray(im)
        for _ in range(args.repeat):
            writer.append_data(out_frame)
    writer.close()

    summary = dict(
        source=str(d), out=str(out), source_frames=n, output_frames=n * args.repeat,
        takeoff_time=takeoff, apex=rec.get("apex_base_z"),
        takeoff_pitch_rate=rec.get("takeoff_pitch_rate_rad_s"),
        min_upright=rec.get("min_upright"), checks=checks,
        candidate_screen_passed=passed,
        note="Frames are from the real physics recording; only annotation overlays and "
             "frame repetition were added. No physics result was fabricated.",
    )
    (out.parent / "demo_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
