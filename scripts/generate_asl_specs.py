#!/usr/bin/env python3
"""Write anatomically grounded ASL fingerspelling specs under gestures/asl/."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "gestures" / "asl"

WEIGHTS = {
    "pose_error": 1.0,
    "relation_error": 1.2,
    "contact_error": 1.6,
    "orientation_error": 0.4,
    "effort": 0.02,
    "smoothness": 0.005,
    "rom_violation": 50.0,
    "tendon_violation": 10.0,
    "stability_violation": 20.0,
}
STABILITY = {"hold_steps": 40, "max_joint_drift_deg": 6, "max_tip_drift_mm": 6}
ORIENT = {
    "wrist_pitch_deg": {"target": 0, "tolerance": 20, "weight": 0.4},
    "wrist_yaw_deg": {"target": 0, "tolerance": 20, "weight": 0.4},
    "palm_normal_world": "forward",
    "palm_normal_tolerance_deg": 35,
}


def J(target, tol=15, w=1.0):
    return {"target": target, "tolerance": tol, "weight": w}


def ext(w=1.0, tol=15):
    return J(5, tol, w)


def flex(mcp=75, pip=85, dip=60, w=1.0, tol=18):
    return mcp, pip, dip, w, tol


def finger(prefix, mcp, pip, dip, w=1.0, tol=18):
    return {
        f"{prefix}_MCP_flex": J(mcp, tol, w),
        f"{prefix}_PIP_flex": J(pip, tol, w),
        f"{prefix}_DIP_flex": J(dip, tol, w),
    }


def closed(prefix, w=0.9):
    return finger(prefix, 75, 85, 60, w=w)


def opened(prefix, w=1.0):
    return finger(prefix, 5, 5, 5, w=w, tol=16)


def hook(prefix, w=1.0):
    return finger(prefix, 40, 70, 40, w=w, tol=18)


def curve(prefix, w=1.0):
    return finger(prefix, 35, 40, 25, w=w, tol=18)


def thumb(cmc_f, cmc_a, mcp, ip, w=1.0, tol=18):
    return {
        "thumb_CMC_flex": J(cmc_f, tol, w),
        "thumb_CMC_abd": J(cmc_a, tol, w),
        "thumb_MCP_flex": J(mcp, tol, w),
        "thumb_IP_flex": J(ip, tol, w),
    }


def wrist(pitch=0, yaw=0, w=0.35):
    return {"wrist_pitch": J(pitch, 20, w), "wrist_yaw": J(yaw, 20, w)}


def abd(index=0, middle=0, ring=0, little=0, w=0.8, tol=10):
    return {
        "index_MCP_abd": J(index, tol, w),
        "middle_MCP_abd": J(middle, tol, w),
        "ring_MCP_abd": J(ring, tol, w),
        "little_MCP_abd": J(little, tol, w),
    }


def spec(letter, joints, relations=None, require=None, forbid=None, notes="", extra=None):
    body = {
        "gesture": f"asl_{letter.lower()}",
        "letter": letter,
        "handedness": "right",
        "model": "myoHand",
        "joints": joints,
        "relations": relations or {},
        "contacts": {"require": require or [], "forbid": forbid or []},
        "orientation": ORIENT,
        "stability": STABILITY,
        "weights": WEIGHTS,
        "notes": notes,
        "dynamic": False,
    }
    if extra:
        body.update(extra)
    return body


def build():
    letters = {}

    # A: fist, thumb adducted along the radial side of the index.
    j = {}
    j.update(closed("index")); j.update(closed("middle")); j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(10, -5, 15, 10, w=1.0))
    j.update(abd(2, 0, -2, -4, w=0.6))
    j.update(wrist())
    letters["A"] = spec("A", j, relations={"thumb_index_tip_distance_mm": {"max": 45, "weight": 0.8}},
                        forbid=["index_tip:palm"], notes="Fist with thumb beside the index finger, not tucked.")

    # B: four fingers extended and together, thumb folded across the palm.
    j = {}
    j.update(opened("index")); j.update(opened("middle")); j.update(opened("ring")); j.update(opened("little"))
    j.update(thumb(25, 20, 35, 20, w=1.1))
    j.update(abd(0, 0, 0, 0, w=1.0, tol=8))
    j.update(wrist())
    letters["B"] = spec("B", j,
                        relations={"index_middle_spread_mm": {"max": 28, "weight": 1.0},
                                   "ring_little_spread_mm": {"max": 30, "weight": 0.7}},
                        notes="Flat hand, fingers adducted, thumb flexed across the palm.")

    # C: open curve.
    j = {}
    j.update(curve("index")); j.update(curve("middle")); j.update(curve("ring")); j.update(curve("little"))
    j.update(thumb(-10, 25, 10, 10, w=1.1))
    j.update(abd(6, 0, -4, -8, w=0.5))
    j.update(wrist())
    letters["C"] = spec("C", j,
                        relations={"thumb_index_tip_distance_mm": {"min": 35, "max": 80, "weight": 1.0}},
                        forbid=["thumb_tip:index_tip"],
                        notes="Curved C: fingers and thumb oppose without closing.")

    # D: index up, others form a circle with the thumb.
    j = {}
    j.update(opened("index", w=1.2))
    j.update(hook("middle")); j.update(hook("ring")); j.update(hook("little"))
    j.update(thumb(5, 25, 20, 15, w=1.1))
    j.update(abd(4, 0, -2, -4, w=0.5))
    j.update(wrist())
    letters["D"] = spec("D", j,
                        relations={"thumb_middle_tip_distance_mm": {"target": 8, "tolerance": 10, "weight": 1.3}},
                        require=["thumb_tip:middle_tip"],
                        forbid=["index_tip:palm"],
                        notes="Index extended; thumb contacts middle/ring to close the D circle.")

    # E: fingertips curled to the palm, thumb tucked in front of the nails / under the curl.
    # myoHand PIP/DIP limits are 90 deg and thumb MCP/IP top out at 40/25, so targets
    # stay inside the reachable envelope. Distal palm contact is scored by distance:
    # a fully curled myoHand fingertip sits ~38 mm from S_grasp, outside an 28 mm gate.
    j = {}
    j.update(finger("index", 55, 82, 65, w=1.1))
    j.update(finger("middle", 55, 82, 65, w=1.1))
    j.update(finger("ring", 55, 82, 65, w=1.0))
    j.update(finger("little", 55, 82, 65, w=1.0))
    j.update(thumb(28, 12, 32, 18, w=1.1))
    j.update(abd(0, 0, 0, 0, w=0.5))
    j.update(wrist())
    letters["E"] = spec("E", j,
                        relations={"index_to_palm_mm": {"max": 50, "weight": 1.0},
                                   "middle_to_palm_mm": {"max": 52, "weight": 0.7},
                                   "thumb_under_fingers": {"target": 1, "tolerance": 0, "weight": 0.8}},
                        notes="Clawed E: fingertips toward the palm, thumb tucked across.")

    # F: OK + three fingers up.
    j = {}
    j.update(hook("index", w=1.2))
    j.update(opened("middle")); j.update(opened("ring")); j.update(opened("little"))
    j.update(thumb(5, 28, 18, 12, w=1.2))
    j.update(abd(2, 4, 0, -6, w=0.6))
    j.update(wrist())
    letters["F"] = spec("F", j,
                        relations={"thumb_index_tip_distance_mm": {"target": 6, "tolerance": 10, "weight": 1.5}},
                        require=["thumb_tip:index_tip"],
                        notes="Thumb-index circle; middle, ring, little extended.")

    # G: index and thumb parallel, pointing sideways (static proxy).
    j = {}
    j.update(opened("index", w=1.2))
    j.update(closed("middle")); j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(-5, 30, 5, 5, w=1.1))
    j.update(abd(2, 0, 0, 0, w=0.4))
    j.update(wrist(pitch=0, yaw=15))
    letters["G"] = spec("G", j,
                        relations={"thumb_index_tip_distance_mm": {"min": 20, "max": 55, "weight": 1.0}},
                        notes="Index and thumb parallel; other fingers closed. Wrist yaw approximates the sideways G.")

    # H: index+middle together, sideways.
    j = {}
    j.update(opened("index", w=1.2)); j.update(opened("middle", w=1.2))
    j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(20, 10, 25, 15, w=0.8))
    j.update(abd(0, 0, 0, 0, w=1.0, tol=8))
    j.update(wrist(yaw=15))
    letters["H"] = spec("H", j,
                        relations={"index_middle_spread_mm": {"max": 25, "weight": 1.1}},
                        notes="Index and middle extended and adducted.")

    # I: pinky up.
    j = {}
    j.update(closed("index")); j.update(closed("middle")); j.update(closed("ring"))
    j.update(opened("little", w=1.3))
    j.update(thumb(20, 8, 25, 15, w=0.8))
    j.update(abd(0, 0, 0, -2, w=0.5))
    j.update(wrist())
    letters["I"] = spec("I", j, forbid=["little_tip:palm"], notes="Little finger extended; others closed.")

    # K: index up, middle forward, thumb between.
    j = {}
    j.update(opened("index", w=1.2))
    j.update(finger("middle", 35, 10, 8, w=1.1, tol=18))
    j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(0, 22, 10, 8, w=1.1))
    j.update(abd(8, -4, 0, 0, w=0.7))
    j.update(wrist())
    letters["K"] = spec("K", j,
                        relations={"thumb_middle_tip_distance_mm": {"max": 35, "weight": 1.0}},
                        notes="Index up, middle angled, thumb between index and middle.")

    # L: index up, thumb out.
    j = {}
    j.update(opened("index", w=1.3))
    j.update(closed("middle")); j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(-8, 35, 0, 0, w=1.2))
    j.update(abd(4, 0, 0, 0, w=0.4))
    j.update(wrist())
    letters["L"] = spec("L", j,
                        relations={"thumb_index_tip_distance_mm": {"min": 50, "weight": 1.0}},
                        notes="L shape: index extended, thumb abducted.")

    # M: three fingers over the tucked thumb. The thumb pad sits under the
    # proximal/middle phalanges, so a strict ring-tip contact is not anatomical.
    j = {}
    j.update(finger("index", 75, 80, 58, w=1.1)); j.update(finger("middle", 75, 80, 58, w=1.1)); j.update(finger("ring", 75, 80, 58, w=1.1))
    j.update(finger("little", 75, 80, 58, w=0.7))
    j.update(thumb(32, 10, 32, 16, w=1.1))
    j.update(abd(0, 0, 0, 0, w=0.4))
    j.update(wrist())
    letters["M"] = spec("M", j,
                        relations={"thumb_under_fingers": {"target": 1, "tolerance": 0, "weight": 1.2},
                                   "thumb_ring_tip_distance_mm": {"max": 75, "weight": 1.0},
                                   "thumb_middle_tip_distance_mm": {"max": 72, "weight": 0.7}},
                        notes="Thumb tucked under index, middle, and ring.")

    # N: two fingers over the thumb.
    j = {}
    j.update(finger("index", 75, 80, 58, w=1.1)); j.update(finger("middle", 75, 80, 58, w=1.1))
    j.update(finger("ring", 75, 80, 58, w=0.8)); j.update(finger("little", 75, 80, 58, w=0.7))
    j.update(thumb(30, 12, 32, 16, w=1.1))
    j.update(wrist())
    letters["N"] = spec("N", j,
                        relations={"thumb_under_fingers": {"target": 1, "tolerance": 0, "weight": 1.2},
                                   "thumb_middle_tip_distance_mm": {"max": 58, "weight": 1.0},
                                   "thumb_index_tip_distance_mm": {"max": 68, "weight": 0.7}},
                        notes="Thumb tucked under index and middle.")

    # O: all fingertips meet the thumb.
    j = {}
    j.update(curve("index", w=1.1)); j.update(curve("middle", w=1.1)); j.update(curve("ring", w=1.0)); j.update(curve("little", w=0.9))
    j.update(thumb(8, 28, 20, 15, w=1.2))
    j.update(abd(2, 0, -2, -4, w=0.4))
    j.update(wrist())
    letters["O"] = spec("O", j,
                        relations={"thumb_index_tip_distance_mm": {"target": 8, "tolerance": 10, "weight": 1.4},
                                   "thumb_middle_tip_distance_mm": {"max": 22, "weight": 1.0}},
                        require=["thumb_tip:index_tip", "thumb_tip:middle_tip"],
                        notes="Rounded O: fingertips meet the thumb.")

    # P: K pointing down.
    j = {}
    j.update(opened("index", w=1.1))
    j.update(finger("middle", 40, 12, 8, w=1.0, tol=18))
    j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(0, 20, 12, 8, w=1.0))
    j.update(wrist(pitch=25))
    letters["P"] = spec("P", j, notes="K-handshape with wrist flexed so the fingers point down.")

    # Q: G pointing down.
    j = {}
    j.update(opened("index", w=1.1))
    j.update(closed("middle")); j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(-5, 28, 8, 5, w=1.0))
    j.update(wrist(pitch=25, yaw=10))
    letters["Q"] = spec("Q", j, notes="G-handshape with wrist flexed so the index/thumb point down.")

    # R: index and middle crossed.
    j = {}
    j.update(opened("index", w=1.2)); j.update(opened("middle", w=1.2))
    j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(18, 10, 22, 12, w=0.8))
    j.update(abd(-6, 8, 0, 0, w=1.2, tol=10))
    j.update(wrist())
    letters["R"] = spec("R", j,
                        relations={"index_middle_crossed": {"target": 1, "tolerance": 0, "weight": 1.5},
                                   "index_middle_spread_mm": {"max": 22, "weight": 0.8}},
                        notes="Index crosses over the middle finger.")

    # S: fist with thumb across the fingers. The thumb wraps the front of the
    # index/middle PIP joints, not the index fingertip (that contact is O/F).
    j = {}
    j.update(finger("index", 75, 80, 58, w=1.1)); j.update(finger("middle", 75, 80, 58, w=1.1))
    j.update(finger("ring", 75, 80, 58, w=1.0)); j.update(finger("little", 75, 80, 58, w=1.0))
    j.update(thumb(18, 8, 28, 16, w=1.2))
    j.update(wrist())
    letters["S"] = spec("S", j,
                        relations={"thumb_over_fingers": {"target": 1, "tolerance": 0, "weight": 1.3},
                                   "thumb_index_tip_distance_mm": {"max": 65, "weight": 1.0}},
                        notes="Fist with thumb wrapped across the front of the fingers.")

    # T: thumb between index and middle.
    j = {}
    j.update(closed("index", w=1.1)); j.update(closed("middle", w=1.0)); j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(15, 18, 20, 10, w=1.2))
    j.update(wrist())
    letters["T"] = spec("T", j,
                        relations={"thumb_index_tip_distance_mm": {"max": 30, "weight": 1.0}},
                        notes="Fist with thumb inserted between index and middle.")

    # U: index+middle together, upright.
    j = {}
    j.update(opened("index", w=1.2)); j.update(opened("middle", w=1.2))
    j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(22, 8, 28, 15, w=0.8))
    j.update(abd(0, 0, 0, 0, w=1.1, tol=8))
    j.update(wrist())
    letters["U"] = spec("U", j,
                        relations={"index_middle_spread_mm": {"max": 24, "weight": 1.2},
                                   "index_middle_abduction_deg": {"max": 10, "weight": 1.0}},
                        notes="Index and middle extended and adducted, upright.")

    # V: index+middle spread.
    j = {}
    j.update(opened("index", w=1.2)); j.update(opened("middle", w=1.2))
    j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(22, 8, 28, 15, w=0.8))
    j.update(abd(12, -10, 0, 0, w=1.3, tol=8))
    j.update(wrist())
    letters["V"] = spec("V", j,
                        relations={"index_middle_abduction_deg": {"min": 16, "weight": 1.4},
                                   "index_middle_spread_mm": {"min": 30, "weight": 1.0}},
                        notes="Index and middle extended and abducted.")

    # W: three fingers spread.
    j = {}
    j.update(opened("index", w=1.2)); j.update(opened("middle", w=1.2)); j.update(opened("ring", w=1.2))
    j.update(closed("little"))
    j.update(thumb(25, 10, 30, 18, w=0.8))
    j.update(abd(12, 0, -10, 0, w=1.2, tol=8))
    j.update(wrist())
    letters["W"] = spec("W", j,
                        relations={"index_middle_spread_mm": {"min": 25, "weight": 1.0},
                                   "middle_ring_spread_mm": {"min": 22, "weight": 1.0}},
                        notes="Index, middle, and ring extended and spread.")

    # X: index hook.
    j = {}
    j.update(hook("index", w=1.3))
    j.update(closed("middle")); j.update(closed("ring")); j.update(closed("little"))
    j.update(thumb(18, 10, 22, 12, w=0.8))
    j.update(wrist())
    letters["X"] = spec("X", j, notes="Index finger hooked at the PIP; other fingers closed.")

    # Y: thumb and pinky out.
    j = {}
    j.update(closed("index")); j.update(closed("middle")); j.update(closed("ring"))
    j.update(opened("little", w=1.3))
    j.update(thumb(-10, 38, 0, 0, w=1.3))
    j.update(abd(0, 0, 0, -8, w=0.7))
    j.update(wrist())
    letters["Y"] = spec("Y", j,
                        relations={"thumb_little_tip_distance_mm": {"min": 55, "weight": 1.0}},
                        notes="Thumb and little finger extended; middle three closed.")

    # J: dynamic, starts as I then traces a J hook.
    j = dict(letters["I"]["joints"])
    letters["J"] = spec(
        "J", j,
        notes="Dynamic J: start from I, then hook the little finger with wrist motion.",
        extra={
            "dynamic": True,
            "keyframes": [
                {"t": 0.0, "hold_steps": 20, "notes": "I handshape", "joints": letters["I"]["joints"]},
                {"t": 0.45, "hold_steps": 16, "notes": "wrist yaw + pinky sweep",
                 "joints": {**letters["I"]["joints"], "wrist_yaw": J(20, 18, 0.6), "little_MCP_flex": J(25, 18, 1.0)}},
                {"t": 1.0, "hold_steps": 16, "notes": "J hook",
                 "joints": {**letters["I"]["joints"], "wrist_yaw": J(-10, 18, 0.6), "little_PIP_flex": J(45, 18, 1.1), "little_DIP_flex": J(30, 18, 0.9)}},
            ],
        },
    )

    # Z: dynamic, index traces a Z.
    j = dict(letters["D"]["joints"])
    j.update(opened("index", w=1.3))
    letters["Z"] = spec(
        "Z", j,
        notes="Dynamic Z: index finger traces a Z in the air.",
        extra={
            "dynamic": True,
            "keyframes": [
                {"t": 0.0, "hold_steps": 16, "notes": "index point, start of Z",
                 "joints": {**opened("index"), **closed("middle"), **closed("ring"), **closed("little"), **thumb(10, 15, 15, 10), **wrist(yaw=-8)}},
                {"t": 0.33, "hold_steps": 12, "notes": "across",
                 "joints": {**opened("index"), **closed("middle"), **closed("ring"), **closed("little"), **thumb(10, 15, 15, 10), **wrist(yaw=15)}},
                {"t": 0.66, "hold_steps": 12, "notes": "diagonal",
                 "joints": {**opened("index"), **closed("middle"), **closed("ring"), **closed("little"), **thumb(10, 15, 15, 10), **wrist(yaw=-10, pitch=15)}},
                {"t": 1.0, "hold_steps": 16, "notes": "across bottom",
                 "joints": {**opened("index"), **closed("middle"), **closed("ring"), **closed("little"), **thumb(10, 15, 15, 10), **wrist(yaw=15, pitch=10)}},
            ],
        },
    )
    return letters


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    letters = build()
    for letter, body in letters.items():
        path = OUT / f"asl_{letter}.json"
        path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
