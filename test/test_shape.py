import numpy as np
import pytest

from cell2image.shape import (
    calc_perimeter_crofton,
    calc_shape_index,
    get_perimeter_estimator,
)

DISC_SHAPE_INDEX = 2 * np.sqrt(np.pi)


def ellipse(
    a: float, b: float, rng: np.random.Generator, size: int = 80
) -> tuple[np.ndarray, float]:
    """Labelled field (cell id 1 on background 0) with an ellipse of semi-axes a, b at a
    random sub-pixel position and orientation, and its true shape index."""
    cx, cy = size / 2 + rng.random(2)
    angle = rng.random() * np.pi
    y, x = np.mgrid[0:size, 0:size]
    u = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
    v = -(x - cx) * np.sin(angle) + (y - cy) * np.cos(angle)
    field = ((u / a) ** 2 + (v / b) ** 2 <= 1).astype(np.int64)
    # Ramanujan's approximation of the ellipse perimeter (exact for a disc)
    h = ((a - b) / (a + b)) ** 2
    perimeter = np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))
    return field, perimeter / np.sqrt(np.pi * a * b)


def mean_relative_error(estimator, a: float, b: float, n: int = 40) -> float:
    rng = np.random.default_rng(0)
    errors = []
    for _ in range(n):
        field, true_shape_index = ellipse(a, b, rng)
        errors.append(calc_shape_index(field, 1, estimator) / true_shape_index - 1)
    return float(np.mean(errors))


def test_crofton_axis_aligned_rectangle():
    # Rows and columns cross the outline twice each; the diagonals 2 (w + h - 1)
    # times each
    w, h = 7, 4
    expected = np.pi / 8 * (2 * h + 2 * w + 2 * 2 * (w + h - 1) / np.sqrt(2))
    assert calc_perimeter_crofton(np.ones((h, w))) == pytest.approx(expected)


def test_crofton_large_disc():
    y, x = np.mgrid[-60:61, -60:61]
    perimeter = calc_perimeter_crofton(x**2 + y**2 <= 50**2)
    # Centred on a pixel, the disc covers 101 rows instead of 100 on average
    assert perimeter == pytest.approx(2 * np.pi * 50, rel=5e-3)


@pytest.mark.parametrize("radius", [2.0, 3.0, 4.5, 7.0, 15.0])
def test_crofton_has_no_size_bias_for_discs(radius):
    estimator = get_perimeter_estimator(method="crofton")
    assert abs(mean_relative_error(estimator, radius, radius)) < 0.02


@pytest.mark.parametrize("a", [4.0, 6.0, 12.0])
def test_crofton_has_no_size_bias_for_ellipses(a):
    estimator = get_perimeter_estimator(method="crofton")
    assert abs(mean_relative_error(estimator, a, a / 2)) < 0.02


def test_convolution_underestimates_small_discs():
    # The reason for the Crofton method: a disc of ~28 pixels
    estimator = get_perimeter_estimator()
    assert mean_relative_error(estimator, 3.0, 3.0) < -0.03


def test_crofton_ignores_other_cells():
    field = np.zeros((30, 30), dtype=np.int64)
    field[5:10, 5:15] = 1
    field[10:20, 5:15] = 2
    estimator = get_perimeter_estimator(method="crofton")
    assert estimator(field, 1) == pytest.approx(calc_perimeter_crofton(field == 1))


def test_default_is_convolution():
    rng = np.random.default_rng(1)
    field, _ = ellipse(6.0, 3.0, rng)
    default = get_perimeter_estimator()
    explicit = get_perimeter_estimator(neighbour_order=8, method="convolution")
    assert default(field, 1) == explicit(field, 1)
    assert default(field, 1) != get_perimeter_estimator(method="crofton")(field, 1)


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="perimeter method"):
        get_perimeter_estimator(method="opencv")
