from __future__ import annotations

import numpy as np

from anima_malinois.motion import last_window, motion_tokens


def test_motion_tokens_shape_and_basic_values():
    boxes = np.array(
        [
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 2.0, 10.0, 10.0],
            [3.0, 5.0, 10.0, 10.0],
        ],
        dtype=np.float32,
    )
    tokens = motion_tokens(boxes)
    assert tokens.shape == (3, 8)
    # center at t=0
    np.testing.assert_allclose(tokens[0, :2], np.array([5.0, 5.0], dtype=np.float32))
    # displacement at t=1 should be (+1, +2)
    np.testing.assert_allclose(tokens[1, 2:4], np.array([1.0, 2.0], dtype=np.float32))


def test_last_window_left_padding():
    tokens = np.arange(16, dtype=np.float32).reshape(2, 8)
    out = last_window(tokens, window=4)
    assert out.shape == (4, 8)
    # first two rows are padding copies of row 0
    np.testing.assert_allclose(out[0], tokens[0])
    np.testing.assert_allclose(out[1], tokens[0])
    np.testing.assert_allclose(out[2], tokens[0])
    np.testing.assert_allclose(out[3], tokens[1])
