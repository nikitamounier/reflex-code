"""ABC observations and DreamFAR joint targets."""

import json
from pathlib import Path

import numpy as np

TASKS = [
    "put_plastic_bottles_in_bin",
    "count_into_opaque_box",
    "spell_cat",
    "conveyor_pick",
    "sort_lego_blocks",
    "throw_plastic_bottles_in_bin",
    "put_relative",
    "ball_tray_balancing",
]


def abc(task, seed, root):
    from ora.playground.presets import JPEG_QUALITY
    from ora.playground.stations.abc_da import DaAbcStation
    from ora.robot.protocol import decode_jpeg_rgb, encode_jpeg_rgb
    from ora.sim.abc.tasks.eval_defaults import resolve_prompt

    cfg = json.loads((Path(root) / "ora/playground/suites/abc_crank.json").read_text())
    station = DaAbcStation(task, seed, "abc_crank", view=False, preset="abc-sim")
    try:
        station.background("studio", "white")
        info = station.reset(seed, task)
        obs = station.capture()
        images = [
            decode_jpeg_rgb(encode_jpeg_rgb(im, JPEG_QUALITY), im.shape) for im in obs["images"]
        ]
        return (
            images,
            obs["state"],
            resolve_prompt(task, info["prompt"], cfg.get("prompt_overrides", {}).get(task)),
        )
    finally:
        if hasattr(station, "close"):
            station.close()


def recorded(path):
    with np.load(path, allow_pickle=False) as data:
        for images, state in zip(data["images"], data["states"], strict=True):
            yield list(images), state


def dreamfar(joints, targets):
    from omni_yam.kinematics import STATION_MJCF, canonical_from_open_grippers, package_root
    from ora.robot.yamctl import EefStateEncoder

    enc = EefStateEncoder(str(package_root() / STATION_MJCF))

    def pose(seq):
        return np.stack(
            [np.array(enc.encode(canonical_from_open_grippers(t)), copy=True) for t in seq]
        ).reshape(-1, 2, 10)

    times = np.arange(0, len(joints) - 14, 5)
    return relative(pose(joints)[times], pose(targets)[times[:, None] + np.arange(5, 10)])


def mat(a):
    u, v = a[..., :3], a[..., 3:6]
    return np.stack([u, v, np.cross(u, v)], axis=-1)


def cols(m):
    return m[..., :, :2].swapaxes(-1, -2).reshape(*m.shape[:-2], 6)


def relative(x, y):
    # x ... 2 10 measured, y ... 5 2 10 target
    r = mat(y[..., 3:9]) @ mat(x[..., None, :, 3:9]).swapaxes(-1, -2)
    z = np.concatenate([y[..., :3] - x[..., None, :, :3], cols(r), y[..., 9:]], -1)
    rd = mat(z[..., 3:9]) @ mat(x[..., None, :, 3:9])
    np.testing.assert_allclose(rd, mat(y[..., 3:9]), atol=1e-6)
    return z
