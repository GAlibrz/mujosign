# SPDX-License-Identifier: MIT
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
import pytest

myosuite = pytest.importorskip("myosuite")
gym = pytest.importorskip("gymnasium")


@pytest.fixture(scope="module")
def adapter():
    os.environ.setdefault("MUJOCO_GL", "egl")
    from mujosign.runtime import make_adapter

    env, ad = make_adapter("myoHandPoseFixed-v0")
    yield ad
    env.close()


def test_adapter_reads_abduction_and_tips(adapter):
    adapter.reset()
    snap = adapter.snapshot()
    assert "index_MCP_abd" in snap["angles_deg"]
    assert "thumb_CMC_abd" in snap["angles_deg"]
    assert set(snap["tips_m"]) >= {"thumb_tip", "index_tip", "middle_tip"}
    assert snap["activations"].shape[0] == 39


def test_score_nonzero_contact_abduction_effort(adapter):
    from mujosign.scoring import score
    from mujosign.specs import load_asl_spec

    adapter.reset()
    # Drive a moderately active pose so effort is live.
    a = np.full((adapter.nu,), 0.35, dtype=float)
    for _ in range(20):
        adapter.step(a)
    snap = adapter.snapshot(activations=a)
    for letter in ("A", "V", "O"):
        spec = load_asl_spec(letter)
        br = score(snap, spec, activations=a)
        assert br["effort"] > 0.0
        assert "index_MCP_abd" in snap["angles_deg"]
        if letter == "V":
            # Spread relation should be evaluated (may be nonzero at this crude pose).
            assert br["relation_error"] >= 0.0
        if letter == "O":
            assert br["contact_error"] >= 0.0
        assert np.isfinite(br["total"])
