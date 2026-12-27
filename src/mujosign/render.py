# SPDX-License-Identifier: MIT
"""Headless multi-view MuJoCo rendering (EGL / OSMesa / GLFW)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_CAMERAS = ("hand_palm", "hand_oblique", "hand_side", "hand_top")
# Readable ASL views on myoHandPoseFixed-v0. Azimuth/elevation were chosen so
# the palm, a 3/4 oblique, and the radial (thumb) side stay in frame.
VIEW_PRESETS = {
    "hand_palm": dict(azimuth=128.0, elevation=-12.0, distance=0.23),
    "hand_oblique": dict(azimuth=152.0, elevation=-20.0, distance=0.23),
    "hand_side": dict(azimuth=38.0, elevation=-16.0, distance=0.24),
    "hand_top": dict(azimuth=118.0, elevation=-32.0, distance=0.24),
}


def configure_headless_gl(backend: Optional[str] = None) -> str:
    chosen = backend or os.environ.get("MUJOCO_GL") or "egl"
    os.environ["MUJOCO_GL"] = chosen
    return chosen


def _model_data(env_or_adapter):
    if hasattr(env_or_adapter, "model") and hasattr(env_or_adapter, "data"):
        return env_or_adapter.model, env_or_adapter.data
    uw = getattr(env_or_adapter, "unwrapped", env_or_adapter)
    return uw.model, uw.data


def list_cameras(model) -> List[str]:
    names = []
    try:
        import mujoco

        for i in range(int(model.ncam)):
            names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or str(i))
    except Exception:
        pass
    return names


def _boost_lighting(model) -> None:
    vis = getattr(model, "vis", None)
    if vis is None:
        return
    head = vis.headlight
    head.ambient[:] = np.maximum(head.ambient, 0.70)
    head.diffuse[:] = np.maximum(head.diffuse, 0.90)
    head.specular[:] = np.maximum(head.specular, 0.30)


def make_hand_camera(model, data, *, azimuth: float = 115.0, elevation: float = -18.0, distance: float = 0.38):
    """Free camera framed on the palm / fingers rather than the whole arm."""
    import mujoco

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    look = None
    for name in ("capitate_r", "capitate", "thirdmc_r", "thirdmc"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            look = np.array(data.xpos[bid], dtype=float)
            break
    if look is None:
        look = np.mean(np.array(data.xpos), axis=0)
    # Bias toward the fingertips so the palm and digits fill the frame.
    tip_ids = []
    for site in ("IFtip_r", "MFtip_r", "THtip_r", "IFtip", "MFtip", "THtip"):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        if sid >= 0:
            tip_ids.append(sid)
    if tip_ids:
        tips = np.mean([data.site_xpos[i] for i in tip_ids], axis=0)
        look = 0.55 * look + 0.45 * tips
    cam.lookat[:] = look
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


_VIEW_CAMERAS = dict(VIEW_PRESETS)


def render_frame(
    env_or_adapter,
    *,
    camera: str | int | None = "hand_palm",
    width: int = 640,
    height: int = 480,
    hide_tendons: bool = True,
) -> np.ndarray:
    import mujoco

    model, data = _model_data(env_or_adapter)
    _boost_lighting(model)
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        if isinstance(camera, str) and camera in _VIEW_CAMERAS:
            cam = make_hand_camera(model, data, **_VIEW_CAMERAS[camera])
        elif camera in (None, "hand_close", "close"):
            cam = make_hand_camera(model, data)
        else:
            cam = camera
        scene_option = mujoco.MjvOption()
        mujoco.mjv_defaultOption(scene_option)
        if hide_tendons:
            scene_option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0
        if hasattr(mujoco.mjtVisFlag, "mjVIS_SITE"):
            scene_option.flags[mujoco.mjtVisFlag.mjVIS_SITE] = 0
        renderer.update_scene(data, camera=cam, scene_option=scene_option)
        frame = renderer.render()
        return np.asarray(frame)
    finally:
        renderer.close()


def render_multiview(
    env_or_adapter,
    *,
    cameras: Sequence[str] = DEFAULT_CAMERAS,
    width: int = 480,
    height: int = 360,
) -> np.ndarray:
    tiles = []
    available = set(list_cameras(_model_data(env_or_adapter)[0]))
    for cam in cameras:
        # Prefer the free-camera ASL presets even when the MJCF also defines
        # a camera with the same name (the named `hand_top` is edge-on).
        if cam in _VIEW_CAMERAS:
            use = cam
        elif cam in available:
            use = cam
        else:
            use = "hand_palm"
        tiles.append(render_frame(env_or_adapter, camera=use, width=width, height=height))
    if not tiles:
        return render_frame(env_or_adapter, width=width, height=height)
    # 2 x N grid
    if len(tiles) == 1:
        return tiles[0]
    if len(tiles) == 2:
        return np.concatenate(tiles, axis=1)
    top = np.concatenate(tiles[:2], axis=1)
    bot_tiles = tiles[2:4]
    while len(bot_tiles) < 2:
        bot_tiles.append(np.zeros_like(tiles[0]))
    bot = np.concatenate(bot_tiles, axis=1)
    return np.concatenate([top, bot], axis=0)


def save_png(path: Path | str, frame: np.ndarray) -> Path:
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(path, frame)
    return path


def save_mp4(path: Path | str, frames: Sequence[np.ndarray], fps: int = 30) -> Path:
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, list(frames), fps=fps)
    return path


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    h = max(left.shape[0], right.shape[0])
    def _pad(img):
        if img.shape[0] == h:
            return img
        pad = np.zeros((h - img.shape[0], img.shape[1], img.shape[2]), dtype=img.dtype)
        return np.concatenate([img, pad], axis=0)
    return np.concatenate([_pad(left), _pad(right)], axis=1)


def rollout_frames(
    adapter,
    excitations: np.ndarray,
    *,
    steps: int = 40,
    camera: str = "hand_palm",
    width: int = 480,
    height: int = 360,
    stride: int = 2,
) -> List[np.ndarray]:
    adapter.reset()
    frames = []
    a = np.asarray(excitations, dtype=np.float32)
    for t in range(int(steps)):
        adapter.step(a)
        if t % max(1, stride) == 0:
            frames.append(render_frame(adapter, camera=camera, width=width, height=height))
    return frames
