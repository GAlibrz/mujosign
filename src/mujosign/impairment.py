# SPDX-License-Identifier: MIT
"""Clinical impairment wrappers around a MyoSuite myoHand env."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from mujosign.nerves import muscle_mask
from mujosign.utils.joint_names import strip_laterality


@dataclass
class ImpairmentConfig:
    name: str = "healthy"
    force_scale: float = 1.0
    palsy: List[str] = field(default_factory=list)
    palsy_scale: float = 0.05
    activation_cap: float = 1.0
    fatigue: bool = False
    fatigue_reset_random: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "force_scale": self.force_scale,
            "palsy": list(self.palsy),
            "palsy_scale": self.palsy_scale,
            "activation_cap": self.activation_cap,
            "fatigue": self.fatigue,
            "fatigue_reset_random": self.fatigue_reset_random,
        }


PRESET_CONDITIONS: Dict[str, ImpairmentConfig] = {
    "healthy": ImpairmentConfig(name="healthy"),
    "sarcopenia_mild": ImpairmentConfig(name="sarcopenia_mild", force_scale=0.7),
    "sarcopenia": ImpairmentConfig(name="sarcopenia", force_scale=0.5),
    "sarcopenia_severe": ImpairmentConfig(name="sarcopenia_severe", force_scale=0.3),
    "ulnar_palsy": ImpairmentConfig(name="ulnar_palsy", palsy=["ulnar"]),
    "median_palsy": ImpairmentConfig(name="median_palsy", palsy=["median"]),
    "radial_palsy": ImpairmentConfig(name="radial_palsy", palsy=["radial"]),
    "fatigue_cap": ImpairmentConfig(name="fatigue_cap", activation_cap=0.55, fatigue=True),
}


class ImpairedEnv:
    """Apply sarcopenia, nerve-palsy masks, activation caps, and optional fatigue."""

    def __init__(self, env, config: ImpairmentConfig, muscle_names: Optional[Sequence[str]] = None):
        self.env = env
        self.config = config
        self.muscle_names = [strip_laterality(n) for n in (muscle_names or [])]
        self._wrapped = env
        self._apply_myosuite_wrappers()
        self._mask = None

    def _apply_myosuite_wrappers(self) -> None:
        cfg = self.config
        env = self.env
        try:
            from myosuite.envs.wrappers import FatigueWrapper, SarcopeniaWrapper
        except Exception:
            FatigueWrapper = None  # type: ignore
            SarcopeniaWrapper = None  # type: ignore

        if cfg.force_scale < 0.999 and SarcopeniaWrapper is not None:
            try:
                env = SarcopeniaWrapper(env, force_scale=float(cfg.force_scale))
            except Exception:
                pass
        if cfg.fatigue and FatigueWrapper is not None:
            try:
                env = FatigueWrapper(env, fatigue_reset_random=bool(cfg.fatigue_reset_random))
            except Exception:
                pass
        self._wrapped = env
        self.env = env

    def bind_adapter(self, adapter) -> None:
        names = adapter.muscle_order or adapter._actuator_names
        self.muscle_names = [strip_laterality(n) for n in names]
        mask = muscle_mask(
            self.muscle_names,
            palsy=self.config.palsy,
            palsy_scale=self.config.palsy_scale,
            healthy_scale=1.0,
        )
        # Combine global sarcopenia with per-muscle palsy.
        combined = [float(self.config.force_scale) * m for m in mask]
        self._mask = combined
        # If MyoSuite sarcopenia wrapper already scaled all muscles, only apply
        # the extra palsy mask. Otherwise scale peak force ourselves.
        already = bool(getattr(adapter.env.unwrapped, "_sarcopenia_applied", False))
        if self.config.palsy:
            adapter.apply_force_scale(1.0 if already else self.config.force_scale, muscle_mask=combined if not already else mask)
        elif not already and self.config.force_scale < 0.999:
            adapter.apply_force_scale(self.config.force_scale)

    def filter_excitation(self, excitations: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(excitations, dtype=float).reshape(-1), 0.0, 1.0)
        cap = float(self.config.activation_cap)
        a = np.minimum(a, cap)
        if self._mask is not None:
            m = np.asarray(self._mask, dtype=float)
            # Palsied muscles cannot be driven even if the policy asks.
            palsy_gate = np.where(m < 0.5 * max(self.config.force_scale, 1e-6), self.config.palsy_scale, 1.0)
            if palsy_gate.shape[0] == a.shape[0]:
                a = a * palsy_gate
        return a.astype(np.float32)

    @property
    def unwrapped(self):
        return self._wrapped.unwrapped

    def reset(self, **kwargs):
        return self._wrapped.reset(**kwargs)

    def step(self, action):
        return self._wrapped.step(action)

    def close(self):
        return self._wrapped.close()

    @property
    def action_space(self):
        return self._wrapped.action_space

    @property
    def observation_space(self):
        return self._wrapped.observation_space


def adaptation_recovery(replay_score: float, adapted_score: float) -> float:
    """Fractional recovery of naive impaired replay: (replay - adapted) / replay."""
    replay = float(replay_score)
    adapted = float(adapted_score)
    if replay <= 1e-9:
        return 0.0
    return (replay - adapted) / replay


def make_impaired_env(env_id: str, config: ImpairmentConfig):
    import gymnasium as gym
    import myosuite  # noqa: F401

    env = gym.make(env_id)
    wrapped = ImpairedEnv(env, config)
    return wrapped
