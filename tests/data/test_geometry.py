from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from reflex.data.geometry import (
    Normalizer,
    absolute_actions,
    interpolate_targets,
    relative_actions,
    rotation_from_rows,
)


def test_rotation_rows_and_reanchor_preserve_absolute_commands(episode):
    absolute = episode.targets.values[20:24]
    anchor = episode.targets.values[3].copy()
    anchor[:, 3:9] = (
        Rotation.from_euler("z", [[80], [-40]], degrees=True).as_matrix()[:, :2].reshape(2, 6)
    )
    relative = relative_actions(anchor, absolute)
    np.testing.assert_allclose(absolute_actions(anchor, relative), absolute, atol=1e-6)
    new_anchor = episode.targets.values[10]
    committed = relative_actions(new_anchor, absolute_actions(anchor, relative))
    np.testing.assert_allclose(absolute_actions(new_anchor, committed), absolute, atol=1e-6)
    np.testing.assert_array_equal(committed[..., 9], absolute[..., 9])


def test_so3_slerp_not_linear_rotation_codes(episode):
    values = episode.targets.values[:2].copy()
    values[0, :, 3:9] = Rotation.from_euler("z", 170, degrees=True).as_matrix()[:2].reshape(6)
    values[1, :, 3:9] = Rotation.from_euler("z", -170, degrees=True).as_matrix()[:2].reshape(6)
    stream = replace(
        episode.targets, time=np.array([0.0, 0.04]), values=values, valid=episode.targets.valid[:2]
    )
    output, valid = interpolate_targets(stream, np.array([0.02]), 0.08)
    matrix, _ = rotation_from_rows(output[..., 3:9])
    np.testing.assert_allclose(matrix[0, 0], np.diag([-1, -1, 1]), atol=1e-6)
    assert valid.all()


def test_invalid_gaps_and_boundaries_are_not_interpolated(episode):
    valid = episode.targets.valid.copy()
    valid[1, 0] = False
    stream = replace(episode.targets, valid=valid)
    output, mask = interpolate_targets(stream, np.array([-0.1, 0, 0.02, 0.04, 4.01]), 0.08)
    assert mask.tolist() == [
        [False, False],
        [True, True],
        [False, True],
        [False, True],
        [False, False],
    ]
    assert (output[~mask] == 0).all()
    _, mask = interpolate_targets(episode.targets, np.array([0.02]), 0.01)
    assert not mask.any()


def test_normalization_is_invertible_preserves_rotations_and_absent_joints(episode):
    normalizer = Normalizer(0.25, 0.4, 0.2)
    encoded = normalizer.encode(episode.states.values)
    np.testing.assert_allclose(normalizer.decode(encoded), episode.states.values, atol=1e-6)
    np.testing.assert_array_equal(encoded[..., 3:9], episode.states.values[..., 3:9])
    assert not encoded[..., 10:].any()
    with pytest.raises(ValueError):
        Normalizer(gripper_scale=0)


def test_degenerate_rotation_is_rejected():
    matrix, valid = rotation_from_rows(np.zeros((2, 6)))
    assert not valid.any() and np.isfinite(matrix).all()
    with pytest.raises(ValueError, match="valid rotations"):
        relative_actions(np.zeros((2, 10)), np.zeros((2, 10)))
