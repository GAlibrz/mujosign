# SPDX-License-Identifier: MIT
"""Shared helpers for constructing a myoHand adapter."""
from __future__ import annotations

from typing import Optional, Tuple

from mujosign.impairment import ImpairmentConfig, ImpairedEnv, PRESET_CONDITIONS
from mujosign.sim_adapter import EnvAdapter
from mujosign.utils.joint_names import DOF_MAP, TIP_SITES, load_muscle_order


def make_adapter(
    env_id: str = "myoHandPoseFixed-v0",
    impairment: Optional[ImpairmentConfig] = None,
) -> Tuple[object, EnvAdapter]:
    import gymnasium as gym
    import myosuite  # noqa: F401

    env = gym.make(env_id)
    wrapper = None
    if impairment is not None and impairment.name != "healthy":
        wrapper = ImpairedEnv(env, impairment)
        env = wrapper.env
    muscle_order = load_muscle_order(env_id)
    adapter = EnvAdapter(env, dof_map=DOF_MAP, tip_sites=TIP_SITES, muscle_order=muscle_order)
    if wrapper is not None:
        wrapper.bind_adapter(adapter)
        adapter._impairment = wrapper  # type: ignore[attr-defined]
    return env, adapter


def resolve_condition(name: str) -> ImpairmentConfig:
    if name not in PRESET_CONDITIONS:
        raise ValueError(f"Unknown condition '{name}'. Options: {list(PRESET_CONDITIONS)}")
    return PRESET_CONDITIONS[name]
