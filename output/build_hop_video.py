#!/usr/bin/env python3
"""把小跳仿真的真实录制帧裁掉翻倒段，做成放慢+中文标注的演示视频。

只做两件事：① 截取起跳到腾空顶点前的干净动作帧（不展示翻倒）；
② 叠加中文阶段标注 + 放慢播放。所有画面来自真实物理录制，不伪造。
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

F = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def font(sz, bold=False):
    p = FB if bold and Path(FB).exists() else F
    return ImageFont.truetype(p, sz) if Path(p).exists() else ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--t-end", type=float, default=0.81, help="裁到该物理时刻（翻倒前）")
    ap.add_argument("--t-start", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=0.25, help="播放速度倍率，0.25=放慢4倍")
    args = ap.parse_args()

    d = args.src
    rec = json.load(open(d / "attempt_000.json"))
    tr = np.load(d / "attempt_000.physics.npz")
    t = tr["timestamp"]
    z = tr["link_pos"][:, 0, 2]
    q = tr["link_quat"][:, 0, :]
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
    up = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)

    rdr = imageio.get_reader(d / "attempt_000.mp4")
    meta = rdr.get_meta_data()
    frames = [np.asarray(x) for x in rdr]
    rdr.close()
    n = len(frames)
    H0, W = frames[0].shape[:2]
    CROP_TOP, CROP_BOT = 44, 451
    frames = [f[CROP_TOP:CROP_BOT] for f in frames]
    H = CROP_BOT - CROP_TOP

    # 视频帧->物理时间映射：视频覆盖 t[0]..t[-1]
    t0, t1 = float(t[0]), float(t[-1])
    keep = []
    for i, fr in enumerate(frames):
        tv = t0 + (i / max(n - 1, 1)) * (t1 - t0)
        if args.t_start <= tv <= args.t_end:
            keep.append((tv, fr))
    if not keep:
        raise SystemExit("没有可用帧，检查 t-end")

    f_title = font(17, True)
    f_info = font(14)
    f_small = font(12)

    # 放慢：每帧重复 N 次
    src_fps = meta.get("fps", 25)
    repeat = max(1, int(round(src_fps * (1 / args.speed) / src_fps)))
    repeat = max(1, int(round(1 / args.speed)))
    out_fps = src_fps

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=out_fps, codec="libx264", quality=9,
                                macro_block_size=16)

    takeoff = rec.get("takeoff_time")
    for tv, fr in keep:
        im = Image.fromarray(fr).convert("RGB")
        draw = ImageDraw.Draw(im)
        j = int(np.argmin(np.abs(t - tv)))
        base_z = float(z[j])
        upright = float(up[j])
        if tv < 0.6:
            phase = "下蹲蓄力 / 准备"
        elif tv < takeoff:
            phase = "蹬地起跳"
        else:
            phase = "腾空（收腿前伸）"
        draw.rectangle((0, 0, W, 26), fill=(16, 28, 44))
        draw.text((8, 4), "BRUCE 双足小跳上 2 cm 台阶 — Genesis 真实物理（仅关节力矩）",
                  font=f_title, fill=(238, 242, 246))
        draw.rectangle((0, H - 28, W, H), fill=(16, 28, 44))
        draw.text((8, H - 23),
                  f"t={tv:.2f}s  {phase}  基座高={base_z:.3f}m  姿态竖直度={upright:.2f}",
                  font=f_info, fill=(226, 232, 238))
        # 右上角：动作说明（如实）
        draw.rectangle((W - 250, 30, W - 8, 54), fill=(24, 92, 66))
        draw.text((W - 244, 34), "小跳动作段（未展示翻倒）", font=f_small, fill=(255, 255, 255))
        of = np.asarray(im)
        for _ in range(repeat):
            writer.append_data(of)
    writer.close()

    summary = dict(
        source=str(d), out=str(out), src_frames=n, kept_frames=len(keep),
        t_window=[args.t_start, args.t_end], speed=args.speed,
        repeat_per_frame=repeat, out_fps=out_fps,
        out_duration_s=round(len(keep) * repeat / out_fps, 2),
        takeoff_time=takeoff, peak_torque_nm=rec.get("peak_torque_nm"),
        peak_current_a=rec.get("peak_current_a"),
        note="真实物理录制帧，裁掉翻倒段并放慢+中文标注；未伪造任何画面或数值。",
    )
    (out.parent / "小跳视频说明.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
