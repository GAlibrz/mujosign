# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mujosign.utils.joint_names import (
    INDEX_MCP_BODY,
    LITTLE_MCP_BODY,
    MIDDLE_MCP_BODY,
    PALM_BODY,
    PALM_SITE,
    resolve_model_name,
    strip_laterality,
)


def _native_model_data(env) -> Tuple[Any, Any]:
    """Return (MjModel, MjData) for MyoSuite 2 (`sim`) or MyoSuite 3 (`model`/`data`)."""
    uw = env.unwrapped
    sim = getattr(uw, "sim", None)
    if sim is not None and getattr(sim, "model", None) is not None:
        model, data = sim.model, sim.data
        model = getattr(model, "_model", model)
        data = getattr(data, "_data", data)
        return model, data
    model = getattr(uw, "model", None) or getattr(uw, "mj_model", None)
    data = getattr(uw, "data", None) or getattr(uw, "mj_data", None)
    if model is None or data is None:
        raise RuntimeError("Could not locate MuJoCo model/data on the environment.")
    model = getattr(model, "_model", model)
    data = getattr(data, "_data", data)
    return model, data


def _collect_names(model, kind: str, count: int) -> List[str]:
    """Collect names for joints/sites/bodies/geoms/actuators."""
    try:
        import mujoco

        enum = {
            "joint": mujoco.mjtObj.mjOBJ_JOINT,
            "site": mujoco.mjtObj.mjOBJ_SITE,
            "body": mujoco.mjtObj.mjOBJ_BODY,
            "geom": mujoco.mjtObj.mjOBJ_GEOM,
            "actuator": mujoco.mjtObj.mjOBJ_ACTUATOR,
        }[kind]
        names = []
        for i in range(int(count)):
            names.append(mujoco.mj_id2name(model, enum, i) or f"{kind}_{i}")
        if any(names):
            return names
    except Exception:
        pass

    adr_name = {
        "joint": "name_jntadr",
        "site": "name_siteadr",
        "body": "name_bodyadr",
        "geom": "name_geomadr",
        "actuator": "name_actuatoradr",
    }[kind]
    names_buf = getattr(model, "names", None)
    adr = getattr(model, adr_name, None)
    out: List[str] = []
    if names_buf is None or adr is None:
        attr = f"{kind}_names"
        return [str(n) for n in getattr(model, attr, [])]
    for i in range(int(count)):
        start = int(adr[i])
        if isinstance(names_buf, (bytes, bytearray)):
            z = names_buf.find(b"\x00", start)
            end = len(names_buf) if z == -1 else z
            out.append(names_buf[start:end].decode("utf-8", "ignore"))
        else:
            end = start
            while end < len(names_buf) and names_buf[end] != 0:
                end += 1
            out.append(bytes(names_buf[start:end]).decode("utf-8", "ignore"))
    return out


class EnvAdapter:
    """
    Thin wrapper around a Gymnasium MyoSuite env that exposes:
      - joint angles in degrees by spec DOF name (via DOF_MAP)
      - fingertip / palm positions
      - muscle activations
      - contact pairs
      - reset/step passthrough

    Solver-facing actions are physiological excitations in [0, 1]. If the
    live env uses MyoSuite's normalized [-1, 1] action space, `step` maps
    [0, 1] → [-1, 1] automatically.
    """

    def __init__(
        self,
        env,
        dof_map: Dict[str, str],
        tip_sites: Dict[str, str],
        muscle_order: Optional[List[str]] = None,
        palm_site: Optional[str] = PALM_SITE,
        palm_body: Optional[str] = PALM_BODY,
    ):
        self.env = env
        self.model, self.data = _native_model_data(env)
        self.sim = getattr(env.unwrapped, "sim", None)
        self.dof_map = dict(dof_map)
        self.tip_sites = dict(tip_sites)
        self.palm_site = palm_site
        self.palm_body = palm_body
        self.nu = int(getattr(self.model, "nu", 0))
        self.muscle_order = list(muscle_order) if muscle_order else None

        self._joint_names = _collect_names(self.model, "joint", int(self.model.njnt))
        self._site_names = _collect_names(self.model, "site", int(self.model.nsite))
        self._body_names = _collect_names(self.model, "body", int(self.model.nbody))
        self._geom_names = _collect_names(self.model, "geom", int(self.model.ngeom))
        self._actuator_names = _collect_names(self.model, "actuator", int(self.model.nu))

        self._joint_name_to_id = {n: i for i, n in enumerate(self._joint_names)}
        self._site_name_to_id = {n: i for i, n in enumerate(self._site_names)}
        self._body_name_to_id = {n: i for i, n in enumerate(self._body_names)}

        self._joint_name_to_qposadr = {}
        self._joint_name_to_range_deg = {}
        for j, name in enumerate(self._joint_names):
            self._joint_name_to_qposadr[name] = int(self.model.jnt_qposadr[j])
            limited = bool(self.model.jnt_limited[j]) if hasattr(self.model, "jnt_limited") else True
            rng = np.array(self.model.jnt_range[j], dtype=float)
            if limited:
                self._joint_name_to_range_deg[name] = (
                    float(np.degrees(rng[0])),
                    float(np.degrees(rng[1])),
                )

        self._resolved_dof_joint = {}
        for spec_dof, model_joint_name in self.dof_map.items():
            resolved = resolve_model_name(model_joint_name, self._joint_names)
            if resolved is not None:
                self._resolved_dof_joint[spec_dof] = resolved

        self._resolved_tip_site = {}
        for key, site_name in self.tip_sites.items():
            resolved = resolve_model_name(site_name, self._site_names)
            if resolved is not None:
                self._resolved_tip_site[key] = resolved

        self._palm_site_resolved = (
            resolve_model_name(self.palm_site, self._site_names) if self.palm_site else None
        )
        self._palm_body_resolved = (
            resolve_model_name(self.palm_body, self._body_names) if self.palm_body else None
        )
        self._index_mcp_body = resolve_model_name(INDEX_MCP_BODY, self._body_names)
        self._middle_mcp_body = resolve_model_name(MIDDLE_MCP_BODY, self._body_names)
        self._little_mcp_body = resolve_model_name(LITTLE_MCP_BODY, self._body_names)

        low = np.asarray(getattr(env.action_space, "low", np.zeros(self.nu)), dtype=float)
        high = np.asarray(getattr(env.action_space, "high", np.ones(self.nu)), dtype=float)
        self._action_low = low
        self._action_high = high
        self._normalized_actions = bool(np.min(low) < -0.1)
        self._palm_forward_ref = None

        if self.muscle_order is None:
            self.muscle_order = list(self._actuator_names)

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        self.reset_episode_clock()
        # myoHand rest palm normal is closer to -Y than world X; cache it so
        # "forward" orientation targets stay reachable for ASL letters.
        try:
            frame = self.get_palm_frame()
            if frame.get("normal") is not None:
                self._palm_forward_ref = np.asarray(frame["normal"], dtype=float).copy()
        except Exception:
            self._palm_forward_ref = None
        return out

    def reset_episode_clock(self) -> None:
        """Keep TimeLimit / OrderEnforcing from truncating a continuous rollout."""
        env = self.env
        seen = set()
        while env is not None and id(env) not in seen:
            seen.add(id(env))
            if hasattr(env, "_elapsed_steps"):
                try:
                    env._elapsed_steps = 0
                except Exception:
                    pass
            env = getattr(env, "env", None)

    def get_state(self) -> Dict[str, Any]:
        """Copy the live MuJoCo state used for continuous co-articulation."""
        data = self.data
        act = getattr(data, "act", None)
        ctrl = getattr(data, "ctrl", None)
        return {
            "qpos": np.array(data.qpos, dtype=float, copy=True),
            "qvel": np.array(data.qvel, dtype=float, copy=True),
            "act": None if act is None or len(act) == 0 else np.array(act, dtype=float, copy=True),
            "ctrl": None if ctrl is None or len(ctrl) == 0 else np.array(ctrl, dtype=float, copy=True),
            "time": float(getattr(data, "time", 0.0)),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore a previously captured MuJoCo state without a full env reset."""
        import mujoco

        qpos = np.asarray(state["qpos"], dtype=float)
        qvel = np.asarray(state["qvel"], dtype=float)
        uw = self.env.unwrapped
        if hasattr(uw, "set_state"):
            uw.set_state(qpos, qvel)
        else:
            self.data.qpos[:] = qpos
            self.data.qvel[:] = qvel
        if state.get("act") is not None and getattr(self.data, "act", None) is not None and len(self.data.act):
            n = min(len(self.data.act), len(state["act"]))
            self.data.act[:n] = np.asarray(state["act"], dtype=float)[:n]
        if state.get("ctrl") is not None and getattr(self.data, "ctrl", None) is not None and len(self.data.ctrl):
            n = min(len(self.data.ctrl), len(state["ctrl"]))
            self.data.ctrl[:n] = np.asarray(state["ctrl"], dtype=float)[:n]
        # Do not restore sim time: a late clock plus TimeLimit makes the next
        # step truncate immediately and freezes co-articulation evals.
        mujoco.mj_forward(self.model, self.data)
        # Keep adapter handles aligned with the live env buffers.
        self.model, self.data = _native_model_data(self.env)
        self.reset_episode_clock()

    def excitations_to_action(self, excitations: np.ndarray) -> np.ndarray:
        a = np.asarray(excitations, dtype=np.float32).reshape(self.nu)
        a = np.clip(a, 0.0, 1.0)
        if self._normalized_actions:
            return (2.0 * a - 1.0).astype(np.float32)
        return a.astype(np.float32)

    def action_to_excitations(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32).reshape(self.nu)
        if self._normalized_actions:
            return np.clip(0.5 * (a + 1.0), 0.0, 1.0)
        return np.clip(a, 0.0, 1.0)

    def step(self, action):
        """Step with either [0, 1] excitations or native env actions."""
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.shape[0] != self.nu:
            raise ValueError(f"Expected action dim {self.nu}, got {a.shape}")
        # Heuristic: solver / library activations live in [0, 1].
        if self._normalized_actions and float(np.min(a)) >= -1e-6:
            a = self.excitations_to_action(a)
        return self.env.step(a)

    def step_excitation(self, excitations):
        return self.env.step(self.excitations_to_action(excitations))

    @staticmethod
    def _deg(x: float) -> float:
        return float(np.degrees(x))

    def get_joint_angles_deg(self) -> Dict[str, float]:
        out = {}
        qpos = self.data.qpos
        for spec_dof, model_joint_name in self._resolved_dof_joint.items():
            addr = self._joint_name_to_qposadr.get(model_joint_name)
            if addr is None:
                continue
            out[spec_dof] = self._deg(qpos[addr])
        return out

    def get_joint_ranges_deg(self) -> Dict[str, Tuple[float, float]]:
        out = {}
        for spec_dof, model_joint_name in self._resolved_dof_joint.items():
            rng = self._joint_name_to_range_deg.get(model_joint_name)
            if rng is not None:
                out[spec_dof] = rng
        return out

    def _site_xpos(self, site_name: Optional[str]) -> Optional[np.ndarray]:
        if not site_name:
            return None
        sid = self._site_name_to_id.get(site_name)
        if sid is None:
            return None
        return np.array(self.data.site_xpos[sid], dtype=float).copy()

    def _body_xpos(self, body_name: Optional[str]) -> Optional[np.ndarray]:
        if not body_name:
            return None
        bid = self._body_name_to_id.get(body_name)
        if bid is None:
            return None
        return np.array(self.data.xpos[bid], dtype=float).copy()

    def _body_xmat(self, body_name: Optional[str]) -> Optional[np.ndarray]:
        if not body_name:
            return None
        bid = self._body_name_to_id.get(body_name)
        if bid is None:
            return None
        return np.array(self.data.xmat[bid], dtype=float).reshape(3, 3).copy()

    def get_fingertip_positions(self) -> Dict[str, np.ndarray]:
        out = {}
        for key, site_name in self._resolved_tip_site.items():
            pos = self._site_xpos(site_name)
            if pos is not None:
                out[key] = pos
        return out

    def get_palm_position(self) -> Optional[np.ndarray]:
        pos = self._site_xpos(self._palm_site_resolved)
        if pos is not None:
            return pos
        return self._body_xpos(self._palm_body_resolved)

    def get_palm_frame(self) -> Dict[str, Optional[np.ndarray]]:
        """Palm origin, distal axis, lateral axis, and palmar normal (world)."""
        origin = self.get_palm_position()
        index_mcp = self._body_xpos(self._index_mcp_body)
        middle_mcp = self._body_xpos(self._middle_mcp_body)
        little_mcp = self._body_xpos(self._little_mcp_body)
        palm_mat = self._body_xmat(self._palm_body_resolved)

        distal = None
        lateral = None
        normal = None
        if origin is not None and middle_mcp is not None:
            distal = middle_mcp - origin
            n = np.linalg.norm(distal)
            distal = distal / n if n > 1e-9 else None
        if index_mcp is not None and little_mcp is not None:
            lateral = index_mcp - little_mcp  # radial (+) for a right hand
            n = np.linalg.norm(lateral)
            lateral = lateral / n if n > 1e-9 else None
        if distal is not None and lateral is not None:
            normal = np.cross(lateral, distal)
            n = np.linalg.norm(normal)
            normal = normal / n if n > 1e-9 else None
        elif palm_mat is not None:
            # Fallback: body z-axis; sign chosen later by scoring if needed.
            normal = palm_mat[:, 2].copy()
            distal = palm_mat[:, 1].copy()
            lateral = palm_mat[:, 0].copy()
        return {
            "origin": origin,
            "distal": distal,
            "lateral": lateral,
            "normal": normal,
        }

    def get_muscle_activations(self) -> np.ndarray:
        act = getattr(self.data, "act", None)
        if act is not None and len(act) == self.nu:
            return np.array(act, dtype=float).copy()
        ctrl = getattr(self.data, "ctrl", None)
        if ctrl is not None and len(ctrl) == self.nu:
            c = np.array(ctrl, dtype=float)
            if self._normalized_actions:
                return np.clip(c, 0.0, 1.0)
            return np.clip(c, 0.0, 1.0)
        return np.zeros((self.nu,), dtype=float)

    def get_contact_pairs(self) -> List[Tuple[str, str]]:
        pairs: List[Tuple[str, str]] = []
        ncon = int(getattr(self.data, "ncon", 0) or 0)
        contact = getattr(self.data, "contact", None)
        if contact is None or ncon <= 0:
            return pairs
        for i in range(ncon):
            c = contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            n1 = self._geom_names[g1] if 0 <= g1 < len(self._geom_names) else str(g1)
            n2 = self._geom_names[g2] if 0 <= g2 < len(self._geom_names) else str(g2)
            pairs.append((n1, n2))
        return pairs

    def snapshot(self, activations: Optional[Sequence[float]] = None) -> Dict[str, Any]:
        frame = self.get_palm_frame()
        act = (
            np.asarray(activations, dtype=float)
            if activations is not None
            else self.get_muscle_activations()
        )
        tips = self.get_fingertip_positions()
        return {
            "angles_deg": self.get_joint_angles_deg(),
            "joint_ranges_deg": self.get_joint_ranges_deg(),
            "tips_m": {k: np.asarray(v, dtype=float) for k, v in tips.items()},
            "palm_pos_m": frame["origin"],
            "palm_normal": frame["normal"],
            "palm_lateral": frame["lateral"],
            "palm_distal": frame["distal"],
            "palm_forward_ref": None if self._palm_forward_ref is None else np.asarray(self._palm_forward_ref, dtype=float).copy(),
            "activations": act,
            "contacts": self.get_contact_pairs(),
            "muscle_names": [strip_laterality(n) for n in (self.muscle_order or [])],
        }

    def apply_force_scale(self, scale: float, muscle_mask: Optional[Sequence[float]] = None) -> None:
        """Scale peak muscle force (`actuator_gainprm[:, 2]`) in place."""
        gain = np.array(self.model.actuator_gainprm, dtype=float)
        base = getattr(self, "_gainprm0", None)
        if base is None:
            self._gainprm0 = gain.copy()
            base = self._gainprm0
        scaled = base.copy()
        scaled[:, 2] = base[:, 2] * float(scale)
        if muscle_mask is not None:
            mask = np.asarray(muscle_mask, dtype=float).reshape(self.nu)
            scaled[:, 2] = base[:, 2] * mask
        self.model.actuator_gainprm[:, 2] = scaled[:, 2]

    def muscle_index(self) -> Dict[str, int]:
        names = self._actuator_names or list(self.muscle_order or [])
        return {strip_laterality(n): i for i, n in enumerate(names)}
