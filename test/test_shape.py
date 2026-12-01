import numpy as np
import pytest

from scipy.ndimage import binary_dilation, binary_erosion

from cell2image.shape import (
    _marching_squares_segments,
    calc_perimeter_crofton,
    calc_perimeter_smoothed,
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


def ragged_disc(radius: float, p: float, rng: np.random.Generator) -> np.ndarray:
    """Disc with each pixel just inside or outside its boundary flipped with
    probability p."""
    field, _ = ellipse(radius, radius, rng)
    disc = field.astype(bool)
    inner = disc & ~binary_erosion(disc)
    outer = binary_dilation(disc) & ~disc
    flip = rng.random(disc.shape) < p
    disc[inner & flip] = False
    disc[outer & flip] = True
    return disc.astype(np.int64)


def test_marching_squares_square():
    # Mask of a 4 x 4 pixel square; the 0.5 contour of the unsmoothed mask joins the
    # midpoints between pixel centres: an octagon with 4 sides of length 3 and 4
    # diagonal sides of length sqrt(2) / 2
    field = np.pad(np.ones((4, 4)), 2)
    starts, ends = _marching_squares_segments(field)
    length = np.linalg.norm(ends - starts, axis=1).sum()
    assert length == pytest.approx(4 * 3 + 4 * np.sqrt(2) / 2)


def _saddle_edge_pairs(field: np.ndarray) -> set[frozenset[str]]:
    """Edges of the square between pixels (1, 1) and (2, 2) joined by its segments."""
    starts, ends = _marching_squares_segments(field)
    in_square = np.all(((starts + ends) / 2 > 1) & ((starts + ends) / 2 < 2), axis=1)

    def edge(point):
        r, c = point
        return {1.0: "top", 2.0: "bottom"}.get(r) or {1.0: "left", 2.0: "right"}[c]

    return {
        frozenset((edge(a), edge(b)))
        for a, b in zip(starts[in_square], ends[in_square])
    }


def test_marching_squares_saddle():
    # Two pixels touching diagonally: one saddle square and six corners cut off, all
    # by segments between edge midpoints
    field = np.pad(np.eye(2), 1)
    starts, ends = _marching_squares_segments(field)
    lengths = np.linalg.norm(ends - starts, axis=1)
    assert lengths == pytest.approx(np.full(8, np.sqrt(2) / 2))
    # Centre value 0.5 >= level: the two pixels are joined, the background corners
    # (top right, bottom left) cut off
    assert _saddle_edge_pairs(field) == {
        frozenset(("top", "right")),
        frozenset(("bottom", "left")),
    }


def test_marching_squares_saddle_separated():
    # Centre value 0.45 < level: the two pixels are separate, their corners (top
    # left, bottom right) cut off
    field = np.pad(0.9 * np.eye(2), 1)
    assert _saddle_edge_pairs(field) == {
        frozenset(("top", "left")),
        frozenset(("bottom", "right")),
    }


def test_smoothed_large_disc():
    y, x = np.mgrid[-60:61, -60:61]
    perimeter = calc_perimeter_smoothed(x**2 + y**2 <= 50**2)
    assert perimeter == pytest.approx(2 * np.pi * 50, rel=2e-3)


@pytest.mark.parametrize("radius", [3.0, 4.5, 7.0, 15.0])
def test_smoothed_has_no_size_bias_for_discs(radius):
    estimator = get_perimeter_estimator(method="smoothed")
    assert abs(mean_relative_error(estimator, radius, radius)) < 0.015


@pytest.mark.parametrize("a", [6.0, 12.0])
def test_smoothed_has_no_size_bias_for_ellipses(a):
    estimator = get_perimeter_estimator(method="smoothed")
    assert abs(mean_relative_error(estimator, a, a / 2)) < 0.015


def test_smoothed_tolerates_ragged_outlines():
    # Flip 20 % of the boundary pixels of a disc of ~200 pixels
    rng = np.random.default_rng(2)
    smoothed, crofton = [], []
    for _ in range(20):
        field = ragged_disc(8.0, 0.2, rng)
        norm = 2 * np.sqrt(np.pi * field.sum())
        smoothed.append(calc_perimeter_smoothed(field) / norm - 1)
        crofton.append(calc_perimeter_crofton(field) / norm - 1)
    assert abs(np.mean(smoothed)) < 0.05
    assert np.mean(crofton) > 0.15


def test_smoothed_sigma_is_passed_on():
    rng = np.random.default_rng(3)
    field, _ = ellipse(6.0, 3.0, rng)
    estimator = get_perimeter_estimator(method="smoothed", sigma=0.8)
    assert estimator(field, 1) == pytest.approx(calc_perimeter_smoothed(field, 0.8))
    assert estimator(field, 1) != pytest.approx(calc_perimeter_smoothed(field, 1.2))


def test_smoothed_ignores_other_cells():
    field = np.zeros((30, 30), dtype=np.int64)
    field[5:10, 5:15] = 1
    field[10:20, 5:15] = 2
    estimator = get_perimeter_estimator(method="smoothed")
    assert estimator(field, 1) == pytest.approx(calc_perimeter_smoothed(field == 1))


def test_smoothed_single_pixel_has_no_contour():
    assert calc_perimeter_smoothed(np.ones((1, 1))) == 0.0


@pytest.mark.parametrize("sigma", [0.0, -1.0])
def test_smoothed_rejects_non_positive_sigma(sigma):
    with pytest.raises(ValueError, match="sigma"):
        calc_perimeter_smoothed(np.ones((3, 3)), sigma)
    with pytest.raises(ValueError, match="sigma"):
        get_perimeter_estimator(method="smoothed", sigma=sigma)
