#!/usr/bin/env python3
"""把一次 BRUCE 跳跃仿真尝试整理成带阶段/指标标注的演示视频。

输入：某次 jump 尝试目录（含 attempt_000.mp4 / attempt_000.json / physics.npz）。
输出：同目录下 demo_annotated.mp4 —— 真实物理仿真画面 + 逐帧状态标注。

注意：本脚本只做可视化，绝不编造物理结果。视频里所有数值来自仿真记录；
标题栏如实标注该次尝试是否通过判据。
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def phase_at(t, takeoff_t, flight=0.254):
    if takeoff_t is None:
        return "PREPARE/PUSH"
    if t < takeoff_t:
        return "PUSH"
    if t < takeoff_t + flight:
        return "FLIGHT"
    return "LANDING"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--title", default="BRUCE jump onto 2 cm platform - physical simulation")
    args = ap.parse_args()

    d = args.attempt_dir
    rec = json.load(open(d / "attempt_000.json"))
    metrics = json.load(open(d / "metrics.json"))
    trace = np.load(d / "attempt_000.physics.npz")
    tstamp = trace["timestamp"]
    lpos = trace["link_pos"]
    box = trace["box_pos"]

    takeoff = rec.get("takeoff_time")
    passed = bool(rec.get("candidate_screen_passed"))
    ok_color = (28, 84, 62) if passed else (124, 45, 45)
    status = "PASS: all criteria" if passed else "RESEARCH RECORD: not qualified"

    f_small = load_font(15)
    f_big = load_font(19)

    reader = imageio.get_reader(d / "attempt_000.mp4")
    meta = reader.get_meta_data()
    fps = meta.get("fps", 25)
    src = [np.asarray(x) for x in reader]
    reader.close()

    out = args.out or (d / "demo_annotated.mp4")
    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8)

    n = len(src)
    for i, frame in enumerate(src):
        im = Image.fromarray(frame).convert("RGB")
        W, H = im.size
        # 时间：源视频按观察时间轴，取物理轨迹对应比例
        frac = i / max(n - 1, 1)
        t = float(tstamp[0] + frac * (tstamp[-1] - tstamp[0]))
        j = int(np.clip(frac * (len(tstamp) - 1), 0, len(tstamp) - 1))

        draw = ImageDraw.Draw(im)
        draw.rectangle((0, 0, W, 30), fill=(18, 30, 45))
        draw.text((10, 6), args.title, font=f_small, fill=(235, 240, 245))

        draw.rectangle((0, H - 34, W, H), fill=(18, 30, 45))
        draw.text((10, H - 28),
                  f"t={t:.2f}s  phase={phase_at(t, takeoff)}  "
                  f"base_z={float(lpos[j, 0, 2]):.3f}m  box_x={float(box[j, 0]):.3f}m",
                  font=f_small, fill=(225, 232, 238))

        # 右上角结果状态（如实，不伪造成功）
        tw = 300
        draw.rectangle((W - tw - 10, 34, W - 10, 66), fill=ok_color)
        draw.text((W - tw, 41), status, font=f_small, fill=(255, 255, 255))

        writer.append_data(np.asarray(im))
    writer.close()

    summary = dict(
        source=str(d),
        video=str(out),
        frames=n,
        fps=fps,
        takeoff_time=takeoff,
        apex_base_z=metrics["attempts"][0].get("apex_base_z"),
        takeoff_pitch_rate=rec.get("takeoff_pitch_rate_rad_s"),
        min_upright=rec.get("min_upright"),
        peak_torque_nm=rec.get("peak_torque_nm"),
        peak_current_a=rec.get("peak_current_a"),
        checks=rec.get("checks"),
        candidate_screen_passed=passed,
        note="Visualization of a real physics rollout. Values are from the recorded trace; "
             "no physics result is fabricated.",
    )
    (d / "demo_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
