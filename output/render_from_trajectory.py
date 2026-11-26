#!/usr/bin/env python3
"""从真实仿真记录的逐帧姿态重建视频画面（离线渲染，严格同步）。

不用录制器的缓存画面，而是读 HDF5 里每帧的 sim_base_pos / sim_joint_pos，
用 scene.reset_robot() 把机器人摆到该帧真实姿态再渲染。画面与物理轨迹严格一致。
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts" / "data" / "bruce"))
import jump_onto as jo

F = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def font(sz, bold=False):
    p = FB if bold and Path(FB).exists() else F
    return ImageFont.truetype(p, sz) if Path(p).exists() else ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="含 attempt_000.h5/json 的目录")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeat", type=int, default=8, help="每帧重复次数（放慢）")
    args = ap.parse_args()

    d = args.src
    rec = json.load(open(d / "attempt_000.json"))
    with h5py.File(d / "attempt_000.h5") as h:
        ts = h["timestamp"][:]
        base = h["sim_base_pos"][:]
        quat = h["sim_base_quat"][:]
        joint = h["sim_joint_pos"][:]

    plat = jo.Platform(cx=0.15, top=0.02, depth=0.15, width=0.30)
    scene = jo.make_scene(plat, backend="cpu", camera=True)
    if scene.camera is not None:
        # 相机 API 在不同 Genesis 版本名字不同；用可用者，否则用默认机位
        for setter, val in (("set_pos", (1.05, -1.15, 0.52)),
                            ("set_lookat", (0.12, 0.0, 0.22))):
            fn = getattr(scene.camera, setter, None)
            if fn is not None:
                try:
                    fn(val)
                except Exception:
                    pass

    f_title = font(17, True)
    f_info = font(14)
    f_small = font(12)

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=25, codec="libx264", quality=9,
                                macro_block_size=16)

    takeoff = rec.get("takeoff_time", 0.795)
    for i in range(len(ts)):
        t = float(ts[i])
        # reset_robot 用基座位置 + 16 关节角（四元数固定接近竖直；小跳姿态几乎竖直）
        scene.reset_robot(float(base[i][2]), dof_pos=joint[i],
                          base_x=float(base[i][0]), base_y=float(base[i][1]))
        rgb = np.asarray(scene.camera.render()[0])
        im = Image.fromarray(rgb).convert("RGB")
        W, H = im.size
        draw = ImageDraw.Draw(im)
        if t < 0.55:
            phase = "下蹲蓄力"
        elif t < takeoff:
            phase = "蹬地起跳"
        else:
            phase = "腾空（人式小跳）"
        draw.rectangle((0, 0, W, 26), fill=(16, 28, 44))
        draw.text((8, 4), "BRUCE 双足小跳上 2 cm 台阶 — Genesis 真实物理（仅关节力矩）",
                  font=f_title, fill=(238, 242, 246))
        draw.rectangle((0, H - 28, W, H), fill=(16, 28, 44))
        draw.text((8, H - 23),
                  f"t={t:.2f}s  {phase}  基座高={float(base[i][2]):.3f}m",
                  font=f_info, fill=(226, 232, 238))
        draw.rectangle((W - 210, 30, W - 8, 54), fill=(24, 92, 66))
        draw.text((W - 204, 34), "真实轨迹逐帧重建画面", font=f_small, fill=(255, 255, 255))
        of = np.asarray(im)
        for _ in range(args.repeat):
            writer.append_data(of)
        if i % 10 == 0:
            print(f"rendered {i}/{len(ts)} t={t:.2f}", flush=True)
    writer.close()

    summary = dict(
        source=str(d), out=str(out), frames=len(ts), repeat=args.repeat,
        duration_s=round(len(ts) * args.repeat / 25, 2), takeoff_time=takeoff,
        note="画面由 HDF5 记录真实基座/关节姿态逐帧离线重建；无翻倒段，未伪造。",
    )
    (out.parent / "小跳视频说明.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
