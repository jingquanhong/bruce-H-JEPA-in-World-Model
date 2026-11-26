#!/usr/bin/env python3
"""Read-only screen of the historical 10 cm step-up reference.

This does not run Genesis, open motor ports, or qualify hardware deployment.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/data/bruce"))
import bruce_expert as reference  # noqa: E402


def episodes(name):
    path = ROOT / "output/bruce_sim_20261113" / (name + ".meta.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    selected = [row for row in rows if row.get("scene") == "step_10"]
    return {
        "episodes": len(selected),
        "completed": sum(bool(row.get("completed")) for row in selected),
        "fell": sum(bool(row.get("fell")) for row in selected),
        "duration_s_range": [
            min(row["n_frames"] / row["record_hz"] for row in selected),
            max(row["n_frames"] / row["record_hz"] for row in selected),
        ],
        "base_actuated": all(bool(row.get("base_actuated")) for row in selected),
    }


def audit():
    trajectory, meta = reference.gen_step_up()
    q_pin = [reference.row_to_pin(row) for row in trajectory]
    model = reference._PIN["model"]
    data = model.createData()
    samples = []
    for t, side in ((0.2, "r"), (0.5, "r"), (0.8, "r"),
                    (2.0, "l"), (2.3, "l"), (2.6, "l")):
        q = q_pin[round(t / reference.DT_TRAJ)]
        pin.centerOfMass(model, data, q)
        com = data.com[0].copy()
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        ankle = data.oMf[model.getFrameId("ankle_pitch_link_" + side)].translation
        samples.append({
            "time_s": t,
            "support_foot": side,
            "com_y_minus_support_ankle_y_m": float(com[1] - ankle[1]),
        })

    positions = np.stack(q_pin)
    lower = model.lowerPositionLimit[7:]
    upper = model.upperPositionLimit[7:]
    joint_violation = np.maximum(positions[:, 7:] - upper, lower - positions[:, 7:])
    joint_speed = np.diff(trajectory[:, 6:16], axis=0) / reference.DT_TRAJ
    return {
        "historical_simulation": {
            "assisted": episodes("bruce_assisted_reference_50"),
            "joint_only": episodes("bruce_joint_trials_40"),
        },
        "reference_trajectory": {
            "duration_s": meta["T"],
            "platform_height_m": meta["h_plat"],
            "modeled_mass_kg": float(pin.computeTotalMass(model)),
            "single_support_lateral_offsets": samples,
            "max_joint_position_limit_violation_rad": float(max(0.0, joint_violation.max())),
            "max_nominal_leg_joint_speed_rad_s": float(np.abs(joint_speed).max()),
        },
        "interpretation": [
            "Historical assisted simulation drives the floating base and is not a hardware controller.",
            "All historical joint-only 10 cm step-up episodes fell before completion.",
            "The reference leaves the modeled COM laterally near the midline while a single foot supports it; it lacks a verified weight-transfer controller.",
            "Joint position range passing does not establish motor speed, current, thermal, foot clearance, or landing feasibility.",
            "No 10 cm hardware motion is authorized by this audit.",
        ],
    }


if __name__ == "__main__":
    result = audit()
    output = Path(__file__).with_name("step10-audit.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
