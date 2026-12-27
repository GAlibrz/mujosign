# SPDX-License-Identifier: MIT
import numpy as np

from mujosign.scoring import (
    contact_error,
    effort_penalty,
    pose_error_deg,
    relation_error,
    score,
)


def _base_spec(**overrides):
    spec = {
        "gesture": "unit",
        "joints": {
            "index_MCP_flex": {"target": 0, "tolerance": 5, "weight": 1.0},
            "index_MCP_abd": {"target": 12, "tolerance": 3, "weight": 1.0},
            "wrist_pitch": {"target": 0, "tolerance": 10, "weight": 0.5},
        },
        "relations": {},
        "contacts": {"require": [], "forbid": []},
        "orientation": {},
        "weights": {
            "pose_error": 1.0,
            "relation_error": 1.0,
            "contact_error": 1.0,
            "orientation_error": 0.5,
            "effort": 1.0,
            "smoothness": 0.0,
            "rom_violation": 0.0,
            "tendon_violation": 0.0,
            "stability_violation": 0.0,
        },
    }
    spec.update(overrides)
    return spec


def test_legacy_pose_error_still_works():
    spec = _base_spec()
    err0 = pose_error_deg({"index_MCP_flex": 0, "index_MCP_abd": 12, "wrist_pitch": 0}, spec)
    err1 = pose_error_deg({"index_MCP_flex": 40, "index_MCP_abd": 12, "wrist_pitch": 0}, spec)
    assert err0 == 0.0
    assert err1 > err0


def test_abduction_error_is_nonzero_and_monotonic():
    spec = _base_spec()
    near = score({"index_MCP_flex": 0, "index_MCP_abd": 12, "wrist_pitch": 0}, spec)
    mid = score({"index_MCP_flex": 0, "index_MCP_abd": 0, "wrist_pitch": 0}, spec)
    far = score({"index_MCP_flex": 0, "index_MCP_abd": -12, "wrist_pitch": 0}, spec)
    assert mid["pose_error"] > near["pose_error"]
    assert far["pose_error"] > mid["pose_error"]
    assert far["pose_error"] > 0


def _tips(index, middle, thumb, palm=(0.0, 0.0, 0.0)):
    return {
        "tips_m": {
            "thumb_tip": np.asarray(thumb, dtype=float),
            "index_tip": np.asarray(index, dtype=float),
            "middle_tip": np.asarray(middle, dtype=float),
            "ring_tip": np.asarray(middle, dtype=float) + np.array([0.0, 0.0, -0.02]),
            "little_tip": np.asarray(middle, dtype=float) + np.array([0.0, 0.0, -0.04]),
        },
        "palm_pos_m": np.asarray(palm, dtype=float),
        "palm_normal": np.array([1.0, 0.0, 0.0]),
        "palm_lateral": np.array([0.0, 0.0, 1.0]),
        "angles_deg": {},
    }


def test_contact_distance_monotonic_for_required_pair():
    spec = _base_spec(contacts={"require": ["thumb_tip:index_tip"], "forbid": []})
    close = _tips(index=(0.01, 0, 0), middle=(0.03, 0, 0), thumb=(0.012, 0, 0))
    far = _tips(index=(0.01, 0, 0), middle=(0.03, 0, 0), thumb=(0.06, 0, 0))
    e_close = contact_error(close, spec)
    e_far = contact_error(far, spec)
    assert e_close == 0.0
    assert e_far > e_close


def test_forbidden_palm_contact_penalized_when_close():
    spec = _base_spec(contacts={"require": [], "forbid": ["index_tip:palm"]})
    close = _tips(index=(0.01, 0, 0), middle=(0.04, 0, 0), thumb=(0.05, 0, 0), palm=(0.0, 0, 0))
    far = _tips(index=(0.08, 0, 0), middle=(0.09, 0, 0), thumb=(0.10, 0, 0), palm=(0.0, 0, 0))
    assert contact_error(close, spec) > contact_error(far, spec)


def test_relation_spread_and_distance():
    spec = _base_spec(
        relations={
            "thumb_index_tip_distance_mm": {"target": 10, "tolerance": 4, "weight": 1.0},
            "index_middle_abduction_deg": {"min": 16, "weight": 1.0},
        }
    )
    good = _tips(index=(0.05, 0, 0.02), middle=(0.05, 0, -0.02), thumb=(0.05, 0, 0.03))
    good["angles_deg"] = {"index_MCP_abd": 12.0, "middle_MCP_abd": -8.0}
    bad = _tips(index=(0.05, 0, 0.005), middle=(0.05, 0, 0.000), thumb=(0.09, 0, 0.03))
    bad["angles_deg"] = {"index_MCP_abd": 1.0, "middle_MCP_abd": 0.0}
    assert relation_error(good, spec) < relation_error(bad, spec)
    assert relation_error(bad, spec) > 0


def test_crossed_fingers_relation():
    spec = _base_spec(relations={"index_middle_crossed": {"target": 1, "tolerance": 0, "weight": 1.0}})
    uncrossed = _tips(index=(0.05, 0, 0.02), middle=(0.05, 0, 0.00), thumb=(0.02, 0, 0))
    crossed = _tips(index=(0.05, 0, -0.01), middle=(0.05, 0, 0.01), thumb=(0.02, 0, 0))
    assert relation_error(crossed, spec) < relation_error(uncrossed, spec)


def test_effort_nonzero_and_monotonic():
    low = effort_penalty(np.full(39, 0.1))
    high = effort_penalty(np.full(39, 0.8))
    zero = effort_penalty(np.zeros(39))
    assert zero == 0.0
    assert high > low > 0.0
    spec = _base_spec()
    s_low = score({"angles_deg": {"index_MCP_flex": 0, "index_MCP_abd": 12, "wrist_pitch": 0}, "activations": np.full(39, 0.1)}, spec)
    s_high = score({"angles_deg": {"index_MCP_flex": 0, "index_MCP_abd": 12, "wrist_pitch": 0}, "activations": np.full(39, 0.8)}, spec)
    assert s_high["effort"] > s_low["effort"]
    assert s_high["total"] > s_low["total"]


def test_myohand_palm_forward_accepts_rest_axis():
    spec = _base_spec(
        orientation={
            "palm_normal_world": "forward",
            "palm_normal_tolerance_deg": 35,
        }
    )
    # myoHand rest palm normal is near -Y, not world X.
    state = {
        "angles_deg": {"index_MCP_flex": 0, "index_MCP_abd": 12, "wrist_pitch": 0},
        "palm_normal": np.array([-0.45, -0.87, -0.18]),
        "palm_forward_ref": np.array([-0.45, -0.87, -0.18]),
    }
    out = score(state, spec)
    assert out["orientation_error"] == 0.0


def test_score_keys_stable():
    spec = _base_spec()
    out = score({"index_MCP_flex": 0.0}, spec)
    for key in (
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
    ):
        assert key in out
