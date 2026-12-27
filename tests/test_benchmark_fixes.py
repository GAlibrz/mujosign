# SPDX-License-Identifier: MIT
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
import pytest

from mujosign.dynamic import is_trajectory, trajectory_activations
from mujosign.impairment import adaptation_recovery
from mujosign.render import DEFAULT_CAMERAS, VIEW_PRESETS
from mujosign.specs import load_asl_spec, validate_spec
from mujosign.utils.joint_names import DOF_MAP
from mujosign.word import interpolate_activations, load_activation_dir

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# myoHandPoseFixed-v0 joint limits in degrees (MyoSuite 3).
JOINT_LIMITS_DEG = {
    "index_MCP_flex": (0.0, 90.0),
    "index_PIP_flex": (0.0, 90.0),
    "index_DIP_flex": (0.0, 90.0),
    "middle_MCP_flex": (0.0, 90.0),
    "middle_PIP_flex": (0.0, 90.0),
    "middle_DIP_flex": (0.0, 90.0),
    "ring_MCP_flex": (0.0, 90.0),
    "ring_PIP_flex": (0.0, 90.0),
    "ring_DIP_flex": (0.0, 90.0),
    "little_MCP_flex": (0.0, 90.0),
    "little_PIP_flex": (0.0, 90.0),
    "little_DIP_flex": (0.0, 90.0),
    "thumb_CMC_flex": (-44.69, 40.11),
    "thumb_CMC_abd": (-28.65, 44.69),
    "thumb_MCP_flex": (-45.0, 40.0),
    "thumb_IP_flex": (-75.0, 25.0),
    "wrist_pitch": (-45.0, 45.0),
    "wrist_yaw": (-10.0, 25.0),
}


def test_camera_presets_are_readable_palm_oblique_radial():
    assert DEFAULT_CAMERAS[:3] == ("hand_palm", "hand_oblique", "hand_side")
    for name in ("hand_palm", "hand_oblique", "hand_side", "hand_top"):
        preset = VIEW_PRESETS[name]
        assert -40.0 <= preset["elevation"] <= 10.0, f"{name} elevation is edge-on"
        assert 0.18 <= preset["distance"] <= 0.32
        assert 0.0 <= preset["azimuth"] <= 180.0
    # Top view must no longer look straight down the fingers.
    assert VIEW_PRESETS["hand_top"]["elevation"] > -50.0
    assert VIEW_PRESETS["hand_palm"]["azimuth"] != VIEW_PRESETS["hand_side"]["azimuth"]
    assert VIEW_PRESETS["hand_oblique"]["azimuth"] != VIEW_PRESETS["hand_palm"]["azimuth"]


def test_hard_thumb_tuck_specs_are_reachable_and_anatomical():
    for letter in ("S", "E", "N", "M"):
        spec = load_asl_spec(letter)
        assert validate_spec(spec) == []
        for dof, rule in spec["joints"].items():
            assert dof in DOF_MAP
            if dof in JOINT_LIMITS_DEG:
                lo, hi = JOINT_LIMITS_DEG[dof]
                target = float(rule["target"])
                assert lo - 1e-6 <= target <= hi + 1e-6, f"{letter} {dof}={target} outside [{lo}, {hi}]"
                # Leave a small margin so CEM is not asked to sit on a hard stop.
                if dof.endswith("_PIP_flex"):
                    assert target <= 85.0
                if dof == "thumb_MCP_flex":
                    assert target <= 35.0
                if dof == "thumb_IP_flex":
                    assert target <= 20.0
        require = spec.get("contacts", {}).get("require") or []
        if letter == "S":
            assert "thumb_tip:index_tip" not in require
            assert "thumb_over_fingers" in spec["relations"]
            assert spec["relations"]["thumb_index_tip_distance_mm"]["max"] >= 40
        if letter == "E":
            assert "index_tip:palm" not in require
            assert spec["relations"]["index_to_palm_mm"]["max"] >= 48
        if letter == "N":
            assert "thumb_tip:middle_tip" not in require
            assert "thumb_under_fingers" in spec["relations"]
        if letter == "M":
            assert "thumb_tip:ring_tip" not in require
            assert "thumb_under_fingers" in spec["relations"]


def test_dynamic_letters_have_reachable_keyframe_targets():
    for letter in ("J", "Z"):
        spec = load_asl_spec(letter)
        assert spec.get("dynamic") is True
        assert len(spec.get("keyframes") or []) >= 3
        for kf in spec["keyframes"]:
            for dof, rule in (kf.get("joints") or {}).items():
                if dof in JOINT_LIMITS_DEG:
                    lo, hi = JOINT_LIMITS_DEG[dof]
                    target = float(rule["target"])
                    assert lo - 1e-6 <= target <= hi + 1e-6, f"{letter} keyframe {dof}={target}"


def test_adaptation_recovery_formula_and_monotone_clip():
    assert adaptation_recovery(100.0, 40.0) == pytest.approx(0.6)
    assert adaptation_recovery(50.0, 50.0) == pytest.approx(0.0)
    # Non-regression means adapted never exceeds replay, so recovery stays >= 0.
    replay, adapted = 80.0, min(80.0, 120.0)
    assert adapted <= replay
    assert adaptation_recovery(replay, adapted) >= 0.0


def test_load_activation_dir_reads_dynamic_keyframes(tmp_path: Path):
    letter_dir = tmp_path / "J"
    letter_dir.mkdir()
    payload = {
        "gesture": "asl_j",
        "letter": "J",
        "activations": [0.2] * 39,
        "keyframes": [
            {"activations": [0.1] * 39, "hold_steps": 8},
            {"activations": [0.3] * 39, "hold_steps": 8},
            {"activations": [0.2] * 39, "hold_steps": 8},
        ],
    }
    (letter_dir / "activation.json").write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_activation_dir(tmp_path)
    assert "J" in loaded
    assert is_trajectory(loaded["J"])
    frames = trajectory_activations(loaded["J"])
    assert len(frames) == 3
    assert frames[1].shape == (39,)


def test_activation_interpolation_still_smooth():
    seq = interpolate_activations(np.zeros(4), np.ones(4), 6)
    assert seq.shape == (6, 4)
    assert np.all(np.diff(seq[:, 0]) >= -1e-9)


@pytest.fixture(scope="module")
def adapter():
    pytest.importorskip("myosuite")
    pytest.importorskip("gymnasium")
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    from mujosign.runtime import make_adapter

    env, ad = make_adapter("myoHandPoseFixed-v0")
    yield ad
    env.close()


def _quick_solve(adapter, letter: str, seed: int = 0):
    from mujosign.scoring import score
    from mujosign.solvers.cem import optimize

    spec = load_asl_spec(letter)
    a, br, _ = optimize(adapter, spec, score, iterations=5, population=12, steps_per_eval=22, seed=seed, verbose=False)
    return np.asarray(a, dtype=float), br


def test_word_coarticulation_keeps_qpos_continuous_and_improves_later_letters(adapter):
    from mujosign.word import run_word

    acts = {}
    for i, letter in enumerate("ASL"):
        from mujosign.scoring import score
        from mujosign.solvers.cem import optimize

        spec = load_asl_spec(letter)
        a, _, _ = optimize(adapter, spec, score, iterations=10, population=18, steps_per_eval=32, seed=i, verbose=False)
        acts[letter] = np.asarray(a, dtype=float)

    naive = run_word(
        adapter,
        "ASL",
        acts,
        hold_steps=28,
        transition_steps=12,
        refine_transitions=False,
        release_steps=0,
    )
    refined = run_word(
        adapter,
        "ASL",
        acts,
        hold_steps=28,
        transition_steps=12,
        refine_transitions=True,
        release_steps=8,
        refine_iters=10,
        refine_pop=18,
        refine_steps=36,
    )
    # Continuous physics: no teleport-sized qpos jumps between recorded steps.
    assert refined["summary"]["max_qpos_step"] < 0.45
    naive_later = [p["accuracy_score"] for p in naive["summary"]["letters"][1:]]
    refined_later = [p["accuracy_score"] for p in refined["summary"]["letters"][1:]]
    assert max(refined_later) < 6000.0
    assert np.mean(refined_later) <= np.mean(naive_later) + 1e-6
    # Later letters should land far below the old 19k-46k drift regime.
    assert refined["summary"]["letters"][1]["accuracy_score"] < 5000.0
    assert refined["summary"]["letters"][2]["accuracy_score"] < 5500.0
    assert naive["summary"]["letters"][2]["accuracy_score"] > refined["summary"]["letters"][2]["accuracy_score"]


def test_dynamic_jz_solve_stores_multiple_keyframes(adapter):
    from mujosign.dynamic import replay_dynamic_letter, solve_dynamic_letter

    for letter in ("J", "Z"):
        spec = load_asl_spec(letter)
        solved = solve_dynamic_letter(
            adapter,
            spec,
            iterations=3,
            population=8,
            steps_per_eval=16,
            seed=3,
        )
        assert solved["n_keyframes"] == len(spec["keyframes"])
        assert len(solved["keyframes"]) >= 3
        q0 = adapter.get_state()["qpos"]
        replay_dynamic_letter(adapter, solved, spec, from_current_state=False)
        q1 = adapter.get_state()["qpos"]
        # Trajectory must actually move the hand across keyframes.
        assert float(np.max(np.abs(q1 - q0))) > 1e-4
        assert solved["scores"]["total"] < 20000.0


def test_impaired_reopt_is_monotone_and_reports_recovery(adapter):
    from mujosign.runtime import make_adapter, resolve_condition
    from scripts.impair_benchmark import _eval_letter, _reopt

    healthy_a, _ = _quick_solve(adapter, "A", seed=1)
    env, impaired = make_adapter("myoHandPoseFixed-v0", impairment=resolve_condition("sarcopenia"))
    try:
        replay = _eval_letter(impaired, "A", healthy_a, steps=18)
        chosen_a, chosen_br, meta = _reopt(
            impaired,
            "A",
            healthy_a,
            seed=9,
            steps=18,
            iterations=3,
            population=8,
        )
        assert chosen_br["total"] <= replay["total"] + 1e-6
        assert meta["adaptation_recovery"] >= -1e-9
        assert meta["scores"]["total"] <= meta["replay_scores"]["total"] + 1e-6
        assert chosen_a.shape[0] == impaired.nu
    finally:
        env.close()


def test_multiview_render_uses_readable_presets(adapter):
    os.environ["MUJOCO_GL"] = "osmesa"
    from mujosign.render import render_frame, render_multiview

    adapter.reset()
    palm = render_frame(adapter, camera="hand_palm", width=160, height=120)
    oblique = render_frame(adapter, camera="hand_oblique", width=160, height=120)
    radial = render_frame(adapter, camera="hand_side", width=160, height=120)
    grid = render_multiview(adapter, width=160, height=120)
    assert palm.shape == (120, 160, 3)
    assert grid.shape[0] == 240 and grid.shape[1] == 320
    # Distinct cameras should not produce identical frames.
    assert not np.array_equal(palm, radial)
    assert not np.array_equal(palm, oblique)
    assert float(palm.mean()) > 1.0
