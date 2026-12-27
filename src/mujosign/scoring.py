# SPDX-License-Identifier: MIT
"""Biomechanical gesture scoring against a GestureSpec.

The public `score` function accepts either a legacy joint-angle dict or a
full simulator snapshot (angles, tips, palm frame, activations, contacts).
Returned keys stay stable for artefact writers and RL loops.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import math

import numpy as np

SCORE_KEYS = (
    "pose_error",
    "relation_error",
    "contact_error",
    "orientation_error",
    "effort",
    "smoothness",
    "rom_violation",
    "tendon_violation",
    "stability_violation",
    "total",
)

TIP_ALIASES = {
    "thumb": "thumb_tip",
    "thumb_tip": "thumb_tip",
    "thumb_pad": "thumb_tip",
    "index": "index_tip",
    "index_tip": "index_tip",
    "index_pad": "index_tip",
    "middle": "middle_tip",
    "middle_tip": "middle_tip",
    "middle_pad": "middle_tip",
    "ring": "ring_tip",
    "ring_tip": "ring_tip",
    "ring_pad": "ring_tip",
    "little": "little_tip",
    "little_tip": "little_tip",
    "pinky": "little_tip",
    "pinky_tip": "little_tip",
    "palm": "palm",
}

FINGER_ORDER = ("thumb", "index", "middle", "ring", "little")

# Contact distance gates (millimetres).
TIP_CONTACT_MM = 18.0
PALM_CONTACT_MM = 28.0
FINGER_PAD_CONTACT_MM = 22.0


def _as_state(state: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(state, Mapping):
        raise TypeError("score() expects a mapping of joint angles or a snapshot dict")
    if "angles_deg" in state or "tips_m" in state or "activations" in state:
        out = dict(state)
        out.setdefault("angles_deg", {})
        return out
    # Legacy: bare {dof: degrees}
    return {"angles_deg": dict(state)}


def _hinge_sq(value: float, target: float, tolerance: float, weight: float) -> float:
    err = abs(float(value) - float(target)) - float(tolerance)
    if err > 0:
        return float(weight) * (err * err)
    return 0.0


def _range_error(value: float, rule: Mapping[str, Any]) -> float:
    w = float(rule.get("weight", 1.0))
    mode = str(rule.get("mode", "value"))
    if "min" in rule or "max" in rule or mode in ("min", "max", "range"):
        err = 0.0
        if "min" in rule and value < float(rule["min"]):
            d = float(rule["min"]) - value
            err += d * d
        if "max" in rule and value > float(rule["max"]):
            d = value - float(rule["max"])
            err += d * d
        if "target" in rule and "tolerance" in rule and mode == "value":
            return _hinge_sq(value, float(rule["target"]), float(rule["tolerance"]), w)
        return w * err
    target = float(rule.get("target", 0.0))
    tol = float(rule.get("tolerance", 0.0))
    return _hinge_sq(value, target, tol, w)


def pose_error_deg(current_deg: Dict[str, float], spec: Dict[str, Any]) -> float:
    total = 0.0
    joints = spec.get("joints", {})
    for dof, rule in joints.items():
        val = float(current_deg.get(dof, 0.0))
        total += _range_error(val, rule)
    return total


def _tip_map(state: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    tips = {}
    raw = state.get("tips_m") or {}
    for k, v in raw.items():
        tips[TIP_ALIASES.get(k, k)] = np.asarray(v, dtype=float).reshape(3)
    palm = state.get("palm_pos_m")
    if palm is not None:
        tips["palm"] = np.asarray(palm, dtype=float).reshape(3)
    return tips


def _pair_distance_mm(tips: Mapping[str, np.ndarray], a: str, b: str) -> Optional[float]:
    aa = TIP_ALIASES.get(a, a)
    bb = TIP_ALIASES.get(b, b)
    if aa not in tips or bb not in tips:
        return None
    return float(np.linalg.norm(tips[aa] - tips[bb]) * 1000.0)


def _contact_threshold_mm(a: str, b: str) -> float:
    names = {TIP_ALIASES.get(a, a), TIP_ALIASES.get(b, b)}
    if "palm" in names:
        return PALM_CONTACT_MM
    if any(n.endswith("_tip") for n in names):
        return TIP_CONTACT_MM
    return FINGER_PAD_CONTACT_MM


def _parse_pair(token: str) -> Tuple[str, str]:
    left, right = token.split(":", 1)
    return left.strip(), right.strip()


def _relation_value(name: str, state: Mapping[str, Any], tips: Mapping[str, np.ndarray]) -> Optional[float]:
    angles = state.get("angles_deg") or {}
    key = name.lower()

    if key.endswith("_tip_distance_mm") or key.endswith("_distance_mm"):
        stem = key.replace("_tip_distance_mm", "").replace("_distance_mm", "")
        parts = stem.split("_")
        # thumb_index, index_middle, finger_palm, etc.
        if len(parts) >= 2:
            a = TIP_ALIASES.get(parts[0], parts[0] + "_tip")
            b = TIP_ALIASES.get(parts[1], parts[1] if parts[1] == "palm" else parts[1] + "_tip")
            return _pair_distance_mm(tips, a, b)

    if key in ("index_middle_abduction_deg", "index_middle_spread_deg"):
        if "index_MCP_abd" in angles and "middle_MCP_abd" in angles:
            return float(angles["index_MCP_abd"] - angles["middle_MCP_abd"])
        d = _pair_distance_mm(tips, "index_tip", "middle_tip")
        return d

    if key in ("middle_ring_abduction_deg", "middle_ring_spread_deg"):
        if "middle_MCP_abd" in angles and "ring_MCP_abd" in angles:
            return float(angles["middle_MCP_abd"] - angles["ring_MCP_abd"])

    if key in ("ring_little_abduction_deg", "ring_little_spread_deg"):
        if "ring_MCP_abd" in angles and "little_MCP_abd" in angles:
            return float(angles["ring_MCP_abd"] - angles["little_MCP_abd"])

    if key.endswith("_spread_mm"):
        stem = key[: -len("_spread_mm")]
        parts = stem.split("_")
        if len(parts) >= 2:
            return _pair_distance_mm(tips, parts[0] + "_tip", parts[1] + "_tip")

    if key in ("index_middle_crossed", "crossed_index_middle"):
        return _crossed_index_middle(state, tips)

    if key in ("thumb_over_fingers", "thumb_over"):
        return _thumb_over_under(state, tips, over=True)

    if key in ("thumb_under_fingers", "thumb_under"):
        return _thumb_over_under(state, tips, over=False)

    if key.endswith("_to_palm_mm"):
        finger = key[: -len("_to_palm_mm")]
        return _pair_distance_mm(tips, finger, "palm")

    # Direct joint alias, e.g. index_MCP_abd
    if name in angles:
        return float(angles[name])
    return None


def _crossed_index_middle(state: Mapping[str, Any], tips: Mapping[str, np.ndarray]) -> Optional[float]:
    """Return +1 when index/middle tip order is swapped along the palm lateral axis."""
    if "index_tip" not in tips or "middle_tip" not in tips:
        return None
    lateral = state.get("palm_lateral")
    if lateral is None:
        # Fallback: compare world-x of tips (right-hand myoHand is roughly aligned).
        delta = float(tips["index_tip"][0] - tips["middle_tip"][0])
    else:
        lat = np.asarray(lateral, dtype=float).reshape(3)
        delta = float(np.dot(tips["index_tip"] - tips["middle_tip"], lat))
    # Uncrossed right hand: index is radial (+) of middle, so delta > 0.
    # Crossed R: index moves to the ulnar side of middle, delta < 0.
    return 1.0 if delta < 0.0 else 0.0


def _thumb_over_under(state: Mapping[str, Any], tips: Mapping[str, np.ndarray], *, over: bool) -> Optional[float]:
    if "thumb_tip" not in tips:
        return None
    finger_tips = [tips[k] for k in ("index_tip", "middle_tip", "ring_tip") if k in tips]
    if not finger_tips:
        return None
    finger_c = np.mean(np.stack(finger_tips, axis=0), axis=0)
    normal = state.get("palm_normal")
    if normal is None:
        # Without a palm normal, use distance: over tends to sit on the dorsal/front of the fist.
        dist = float(np.linalg.norm(tips["thumb_tip"] - finger_c) * 1000.0)
        return 1.0 if (dist < 35.0 if over else dist < 25.0) else 0.0
    n = np.asarray(normal, dtype=float).reshape(3)
    rel = float(np.dot(tips["thumb_tip"] - finger_c, n))
    # Palmar normal points out of the palm. Thumb-over sits on the palmar/front side
    # of a closed fist (positive relative to finger centroid along a flipped axis
    # depending on model). Use absolute geometry: over => thumb closer to palm front.
    palm = tips.get("palm")
    if palm is not None:
        thumb_to_palm = float(np.dot(tips["thumb_tip"] - palm, n))
        fingers_to_palm = float(np.dot(finger_c - palm, n))
        # Over: thumb is more palmar / in front of the curled fingers.
        is_over = thumb_to_palm > fingers_to_palm - 0.004
        is_under = not is_over
    else:
        is_over = rel > 0.0
        is_under = rel <= 0.0
    flag = is_over if over else is_under
    return 1.0 if flag else 0.0


def relation_error(state: Mapping[str, Any], spec: Mapping[str, Any]) -> float:
    relations = spec.get("relations") or {}
    if not relations:
        return 0.0
    tips = _tip_map(state)
    total = 0.0
    missing_penalty = 25.0
    for name, rule in relations.items():
        value = _relation_value(name, state, tips)
        if value is None:
            total += missing_penalty * float(rule.get("weight", 1.0))
            continue
        total += _range_error(float(value), rule)
        # Binary relation targets (crossed / thumb-over) default to target 1.
        if "target" not in rule and "min" not in rule and "max" not in rule:
            total += _hinge_sq(float(value), 1.0, 0.0, float(rule.get("weight", 1.0)))
    return total


def contact_error(state: Mapping[str, Any], spec: Mapping[str, Any]) -> float:
    contacts = spec.get("contacts") or {}
    require = list(contacts.get("require") or [])
    forbid = list(contacts.get("forbid") or [])
    if not require and not forbid:
        return 0.0
    tips = _tip_map(state)
    total = 0.0
    live_pairs = set()
    for a, b in state.get("contacts") or []:
        live_pairs.add(frozenset((str(a).lower(), str(b).lower())))

    def _geom_hit(a: str, b: str) -> bool:
        tokens_a = {a, TIP_ALIASES.get(a, a), a.replace("_tip", ""), a.replace("_pad", "")}
        tokens_b = {b, TIP_ALIASES.get(b, b), b.replace("_tip", ""), b.replace("_pad", "")}
        for ga, gb in live_pairs:
            if any(t in ga for t in tokens_a) and any(t in gb for t in tokens_b):
                return True
            if any(t in gb for t in tokens_a) and any(t in ga for t in tokens_b):
                return True
        return False

    for token in require:
        a, b = _parse_pair(token)
        dist = _pair_distance_mm(tips, a, b)
        thresh = _contact_threshold_mm(a, b)
        if dist is None:
            total += 40.0
            continue
        excess = dist - thresh
        if excess > 0 and not _geom_hit(a, b):
            total += excess * excess
        elif excess > 0:
            # Touching in contact list but tips still a bit far: mild residual.
            total += 0.15 * excess * excess

    for token in forbid:
        a, b = _parse_pair(token)
        dist = _pair_distance_mm(tips, a, b)
        thresh = _contact_threshold_mm(a, b)
        if dist is None:
            continue
        gap = thresh - dist
        if gap > 0 or _geom_hit(a, b):
            total += max(gap, 1.0) ** 2
    return total


def orientation_error(state: Mapping[str, Any], spec: Mapping[str, Any]) -> float:
    ori = spec.get("orientation") or {}
    if not ori:
        return 0.0
    angles = state.get("angles_deg") or {}
    total = 0.0
    if "wrist_pitch_deg" in ori:
        rule = ori["wrist_pitch_deg"]
        total += _hinge_sq(
            float(angles.get("wrist_pitch", 0.0)),
            float(rule.get("target", 0.0)),
            float(rule.get("tolerance", 0.0)),
            float(rule.get("weight", 0.5)),
        )
    if "wrist_yaw_deg" in ori:
        rule = ori["wrist_yaw_deg"]
        total += _hinge_sq(
            float(angles.get("wrist_yaw", 0.0)),
            float(rule.get("target", 0.0)),
            float(rule.get("tolerance", 0.0)),
            float(rule.get("weight", 0.5)),
        )
    palm_target = ori.get("palm_normal_world", "any")
    normal = state.get("palm_normal")
    if palm_target and palm_target != "any" and normal is not None:
        n = np.asarray(normal, dtype=float).reshape(3)
        nn = np.linalg.norm(n)
        if nn > 1e-9:
            n = n / nn
            targets = {
                "forward": np.array([1.0, 0.0, 0.0]),
                "up": np.array([0.0, 0.0, 1.0]),
            }
            # myoHand palm often faces -X; accept the closer of ±axis.
            axis = targets.get(str(palm_target))
            if axis is not None:
                candidates = [axis, -axis]
                ref = state.get("palm_forward_ref")
                if ref is not None:
                    ref_n = np.asarray(ref, dtype=float).reshape(3)
                    rn = np.linalg.norm(ref_n)
                    if rn > 1e-9:
                        ref_n = ref_n / rn
                        candidates.extend([ref_n, -ref_n])
                # Also accept the live palmar Y axis used by myoHandPoseFixed-v0.
                candidates.extend([np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0])])
                cos = max(float(np.dot(n, c)) for c in candidates)
                cos = min(1.0, max(-1.0, cos))
                ang = math.degrees(math.acos(cos))
                tol = float(ori.get("palm_normal_tolerance_deg", 20.0))
                excess = max(0.0, ang - tol)
                total += excess * excess
    return total


def effort_penalty(activations: Optional[Sequence[float]]) -> float:
    """Mean squared activation across muscles (0 if unknown)."""
    if activations is None:
        return 0.0
    a = np.asarray(activations, dtype=float).reshape(-1)
    if a.size == 0:
        return 0.0
    a = np.clip(a, 0.0, 1.0)
    return float(np.mean(a * a))


def smoothness_penalty(
    activations: Optional[Sequence[float]],
    prev_activations: Optional[Sequence[float]],
) -> float:
    if activations is None or prev_activations is None:
        return 0.0
    a = np.asarray(activations, dtype=float).reshape(-1)
    b = np.asarray(prev_activations, dtype=float).reshape(-1)
    n = min(a.size, b.size)
    if n == 0:
        return 0.0
    d = a[:n] - b[:n]
    return float(np.mean(d * d))


def rom_violation(state: Mapping[str, Any]) -> float:
    angles = state.get("angles_deg") or {}
    ranges = state.get("joint_ranges_deg") or {}
    total = 0.0
    for dof, val in angles.items():
        rng = ranges.get(dof)
        if not rng:
            continue
        lo, hi = float(rng[0]), float(rng[1])
        v = float(val)
        if v < lo:
            d = lo - v
            total += d * d
        elif v > hi:
            d = v - hi
            total += d * d
    return total


def tendon_violation(state: Mapping[str, Any]) -> float:
    lengths = state.get("tendon_lengths")
    limits = state.get("tendon_limits")
    if lengths is None or limits is None:
        return 0.0
    total = 0.0
    for L, lim in zip(lengths, limits):
        lo, hi = float(lim[0]), float(lim[1])
        if L < lo:
            total += (lo - L) ** 2
        elif L > hi:
            total += (L - hi) ** 2
    return total


def stability_violation(state: Mapping[str, Any], spec: Mapping[str, Any]) -> float:
    window = state.get("hold_window")
    if not window:
        return 0.0
    stab = spec.get("stability") or {}
    max_joint = float(stab.get("max_joint_drift_deg", 5.0))
    max_tip = float(stab.get("max_tip_drift_mm", 5.0))
    total = 0.0
    angles = [np.asarray(list((w.get("angles_deg") or {}).values()), dtype=float) for w in window]
    if len(angles) >= 2 and angles[0].size:
        stacked = np.stack(angles, axis=0)
        drift = np.max(stacked, axis=0) - np.min(stacked, axis=0)
        excess = np.maximum(0.0, drift - max_joint)
        total += float(np.sum(excess * excess))
    tips_series = []
    for w in window:
        tips = w.get("tips_m") or {}
        if tips:
            tips_series.append(np.concatenate([np.asarray(v, dtype=float).reshape(3) for v in tips.values()]))
    if len(tips_series) >= 2:
        stacked = np.stack(tips_series, axis=0) * 1000.0
        drift = np.max(stacked, axis=0) - np.min(stacked, axis=0)
        excess = np.maximum(0.0, drift - max_tip)
        total += float(np.sum(excess * excess))
    return total


def score(
    state: Mapping[str, Any],
    spec: Dict[str, Any],
    activations: Optional[Sequence[float]] = None,
    prev_activations: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    snap = _as_state(state)
    angles = snap.get("angles_deg") or {}
    acts = activations if activations is not None else snap.get("activations")
    prev = prev_activations if prev_activations is not None else snap.get("prev_activations")

    pe = pose_error_deg(angles, spec)
    rel = relation_error(snap, spec)
    ce = contact_error(snap, spec)
    oe = orientation_error(snap, spec)
    ef = effort_penalty(acts)
    sm = smoothness_penalty(acts, prev)
    rom = rom_violation(snap)
    ten = tendon_violation(snap)
    stb = stability_violation(snap, spec)

    weights = spec.get("weights") or {}
    total = (
        float(weights.get("pose_error", 1.0)) * pe
        + float(weights.get("relation_error", 1.0)) * rel
        + float(weights.get("contact_error", 1.0)) * ce
        + float(weights.get("orientation_error", 0.5)) * oe
        + float(weights.get("effort", 0.01)) * ef
        + float(weights.get("smoothness", 0.0)) * sm
        + float(weights.get("rom_violation", 0.0)) * rom
        + float(weights.get("tendon_violation", 0.0)) * ten
        + float(weights.get("stability_violation", 0.0)) * stb
    )
    return {
        "pose_error": float(pe),
        "relation_error": float(rel),
        "contact_error": float(ce),
        "orientation_error": float(oe),
        "effort": float(ef),
        "smoothness": float(sm),
        "rom_violation": float(rom),
        "tendon_violation": float(ten),
        "stability_violation": float(stb),
        "total": float(total),
    }


def score_adapter(adapter, spec: Dict[str, Any], activations=None, prev_activations=None) -> Dict[str, float]:
    snap = adapter.snapshot(activations=activations)
    if prev_activations is not None:
        snap["prev_activations"] = prev_activations
    return score(snap, spec, activations=snap.get("activations"), prev_activations=prev_activations)
