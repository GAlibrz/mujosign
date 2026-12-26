# SPDX-License-Identifier: MIT
import numpy as np

from mujosign.nerves import PALSY_GROUPS, muscle_mask
from mujosign.utils.joint_names import DEFAULT_MUSCLE_ORDER
from mujosign.word import interpolate_activations


def test_palsy_masks_cover_known_muscles():
    assert "FCU" in PALSY_GROUPS["ulnar"]
    assert "FPL" in PALSY_GROUPS["median"]
    assert "EDC2" in PALSY_GROUPS["radial"]
    mask = muscle_mask(DEFAULT_MUSCLE_ORDER, palsy=["ulnar"], palsy_scale=0.05)
    idx = {n: i for i, n in enumerate(DEFAULT_MUSCLE_ORDER)}
    assert mask[idx["FCU"]] == 0.05
    assert mask[idx["ECRL"]] == 1.0
    assert len(mask) == 39


def test_activation_interpolation_endpoints_and_shape():
    a0 = np.zeros(39)
    a1 = np.ones(39)
    seq = interpolate_activations(a0, a1, 5)
    assert seq.shape == (5, 39)
    assert np.allclose(seq[0], a0)
    assert seq[-1].mean() < 1.0
