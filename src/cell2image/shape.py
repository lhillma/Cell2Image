from functools import lru_cache
from typing import Callable, Literal

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve2d

import cell2image.image as cimg

# re-exported: create_mask_procedurally used to live here
from cell2image.neighbourhood import create_mask_procedurally  # noqa: F401


def calc_xi_numerically(neighbour_order: int) -> int:
    """
    Numerically calculate the correction factor xi for a given neighbour order.

    Args:
        neighbour_order (int): The neighbour order for which to calculate the
            correction factor.

    Returns:
        int: The correction factor xi.

    Examples:

    >>> calc_xi_numerically(1)
    1

    >>> calc_xi_numerically(2)
    3

    >>> calc_xi_numerically(8)
    36

    >>> calc_xi_numerically(100)
    2850

    >>> calc_xi_numerically(1000)
    130181
    """
    mask = create_mask_procedurally(neighbour_order)
    pivot = mask.shape[0] // 2
    weights = np.arange(pivot, 0, -1)
    submask = mask[:pivot]

    xi = int(np.sum(weights @ submask))
    return xi


def crop_cell_shape(field: np.ndarray, cell_id: int) -> np.ndarray:
    img = (
        cimg._shift_cell_id_to_centre(field, cell_id, size=field.shape[0]) == cell_id
    ).astype(np.uint8)

    xcoords, ycoords = np.where(img != 0)
    x_min, x_max = xcoords.min(), xcoords.max() + 1
    y_min, y_max = ycoords.min(), ycoords.max() + 1
    return img[x_min:x_max, y_min:y_max]


def calc_perimeter_crofton(cell_img: np.ndarray) -> float:
    """
    Estimate the perimeter of an object with the Cauchy-Crofton formula.

    The perimeter of a curve is half the integral, over all directions and positions,
    of the number of times a straight line crosses it. The integral is discretised with
    the lines through the pixel centres in four directions: rows and columns (spacing
    1) and both diagonals (spacing 1/sqrt(2)). A crossing is a change between object
    and background between two neighbouring pixels along such a line:

        P = pi / 8 * (n_rows + n_columns + (n_diagonal + n_antidiagonal) / sqrt(2))

    Unlike the convolution estimator, this one does not average over a neighbourhood
    of several pixels, so it does not underestimate the perimeter of small or strongly
    curved objects. Its value depends more on the orientation of the object (within a
    few percent for objects of a few dozen pixels), and it counts every step of a
    ragged outline: if 10 % of the boundary pixels of a disc are flipped at random,
    its perimeter comes out ~12 % too long (convolution ~2 %, smoothed ~2 %). For
    segmented images, ``calc_perimeter_smoothed`` is usually the better choice.

    Args:
        cell_img (np.ndarray): Binary image of the object (non-zero = object). The
            image is padded with background, so object pixels on its border count as
            boundary.

    Returns:
        float: The estimated perimeter in pixel units.

    Examples:

    A disc of radius 40 (true perimeter 251.3; centred on a pixel, it covers 81 rows
    instead of 80 on average):

    >>> y, x = np.mgrid[-50:51, -50:51]
    >>> round(calc_perimeter_crofton(x**2 + y**2 <= 40**2), 1)
    252.7
    """
    img = np.pad(cell_img != 0, 1)
    n_rows = np.count_nonzero(img[:, 1:] != img[:, :-1])
    n_columns = np.count_nonzero(img[1:, :] != img[:-1, :])
    n_diagonal = np.count_nonzero(img[1:, 1:] != img[:-1, :-1])
    n_antidiagonal = np.count_nonzero(img[1:, :-1] != img[:-1, 1:])
    return float(
        np.pi / 8 * (n_rows + n_columns + (n_diagonal + n_antidiagonal) / np.sqrt(2))
    )


def _marching_squares_segments(
    field: np.ndarray, level: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """
    Line segments of the contour ``field == level`` (marching squares).

    Every square of four neighbouring pixel centres that the contour passes through
    contributes one segment (two at a saddle) between the points on its edges where
    the field crosses the level, found by linear interpolation. The segments are not
    joined into closed curves; their total length is the contour length.

    Returns:
        tuple[np.ndarray, np.ndarray]: Start and end points of the segments, each of
        shape (n_segments, 2), in (row, column) pixel coordinates.
    """
    # Corners of every square: top left, top right, bottom right, bottom left
    corners = (field[:-1, :-1], field[:-1, 1:], field[1:, 1:], field[1:, :-1])
    rows, cols = np.mgrid[0 : field.shape[0] - 1, 0 : field.shape[1] - 1]
    offsets = ((0, 0), (0, 1), (1, 1), (1, 0))

    # Edges top, right, bottom, left as pairs of corner indices
    hits, points = [], []
    for start, end in ((0, 1), (1, 2), (3, 2), (0, 3)):
        v1, v2 = corners[start], corners[end]
        hit = (v1 >= level) != (v2 >= level)
        # Fraction of the way from the start corner to the crossing (0 if no hit)
        t = np.where(hit, (level - v1) / np.where(hit, v2 - v1, 1.0), 0.0)
        p1 = np.stack([rows + offsets[start][0], cols + offsets[start][1]], axis=-1)
        p2 = np.stack([rows + offsets[end][0], cols + offsets[end][1]], axis=-1)
        hits.append(hit)
        points.append(p1 + t[..., None] * (p2 - p1))
    hits = np.stack(hits, axis=-1)  # (rows, cols, 4 edges)
    points = np.stack(points, axis=-2)  # (rows, cols, 4 edges, 2)
    n_hits = hits.sum(axis=-1)

    # Ordinary squares: the contour crosses two edges, one segment between them
    two = n_hits == 2
    two_points = points[two]
    first, second = np.nonzero(hits[two])[1].reshape(-1, 2).T
    index = np.arange(len(two_points))
    starts = [two_points[index, first]]
    ends = [two_points[index, second]]

    # Saddles: all four edges crossed. If the centre (mean of the corners) is on
    # the same side as the top-left corner, the contour cuts off the top-right and
    # bottom-left corners (segments top-right, bottom-left); otherwise the top-left
    # and bottom-right corners (segments top-left, bottom-right).
    four = n_hits == 4
    if np.any(four):
        four_points = points[four]
        centre_inside = sum(c[four] for c in corners) / 4 >= level
        joined = (centre_inside == (corners[0][four] >= level))[:, None]
        top, right, bottom, left = (four_points[:, k] for k in range(4))
        starts += [top, bottom]
        ends += [np.where(joined, right, left), np.where(joined, left, right)]
    return np.concatenate(starts), np.concatenate(ends)


def _smoothed_perimeter_uncalibrated(cell_img: np.ndarray, sigma: float) -> float:
    """Curvature-corrected length of the 0.5 contour of the Gaussian-smoothed mask."""
    pad = int(np.ceil(4 * sigma)) + 2
    field = gaussian_filter(
        np.pad((cell_img != 0).astype(float), pad), sigma, mode="constant"
    )
    starts, ends = _marching_squares_segments(field, 0.5)
    lengths = np.linalg.norm(ends - starts, axis=1)

    # Curvature of the level lines, kappa = div(grad f / |grad f|)
    grad_rows, grad_cols = np.gradient(field)
    norm = np.hypot(grad_rows, grad_cols) + 1e-12
    curvature = np.gradient(grad_rows / norm, axis=0) + np.gradient(
        grad_cols / norm, axis=1
    )
    # Bilinear interpolation of the curvature at the segment midpoints
    mid = (starts + ends) / 2
    r0 = np.floor(mid[:, 0]).astype(int)
    c0 = np.floor(mid[:, 1]).astype(int)
    dr, dc = mid[:, 0] - r0, mid[:, 1] - c0
    kappa = (
        curvature[r0, c0] * (1 - dr) * (1 - dc)
        + curvature[r0 + 1, c0] * dr * (1 - dc)
        + curvature[r0, c0 + 1] * (1 - dr) * dc
        + curvature[r0 + 1, c0 + 1] * dr * dc
    )
    # Smoothing with a Gaussian of width sigma moves the contour like curvature flow
    # for a time sigma^2 / 2, which shortens it by (sigma^2 / 2) * integral of
    # kappa^2 along the contour (to first order); add that back.
    return float(np.sum(lengths) + sigma**2 / 2 * np.sum(kappa**2 * lengths))


def _check_sigma(sigma: float) -> None:
    if not sigma > 0:
        raise ValueError(f"sigma must be positive, got {sigma!r}")


@lru_cache
def _smoothed_calibration(sigma: float) -> float:
    """Ratio of the uncalibrated smoothed estimate to the true perimeter for a large
    disc (radius 60), averaged over four sub-pixel positions."""
    rows, cols = np.mgrid[0:141, 0:141]
    ratios = [
        _smoothed_perimeter_uncalibrated(
            (rows - 70 - dr) ** 2 + (cols - 70 - dc) ** 2 <= 60**2, sigma
        )
        / (2 * np.pi * 60)
        for dr, dc in ((0.0, 0.0), (0.25, 0.5), (0.5, 0.25), (0.75, 0.75))
    ]
    return float(np.mean(ratios))


def calc_perimeter_smoothed(cell_img: np.ndarray, sigma: float = 1.0) -> float:
    """
    Estimate the perimeter of an object from its smoothed outline.

    The binary mask is smoothed with a Gaussian of width ``sigma`` (pixels), which
    removes the pixel steps of the outline and ragged boundary pixels, and the
    sub-pixel contour at level 0.5 is measured with marching squares. Smoothing also
    rounds off real curvature; to first order this shortens the contour by
    (sigma^2 / 2) times the integral of the squared curvature along it, which is
    measured on the contour and added back. Finally, the estimate is divided by its
    ratio for a large disc (``_smoothed_calibration``), so that large objects come out
    unbiased.

    For sigma = 1, the shape index of discs and ellipses is within ~1 % for objects
    of ~28 pixels and larger (convolution: -4 % at 28 pixels), and flipping 10 % of
    the boundary pixels of a disc lengthens the perimeter by ~2 % (Crofton: ~12 %).
    Outline features smaller than ~sigma are smoothed away, as by any estimator that
    ignores pixel noise. Objects that are themselves not much larger than sigma are
    underestimated, and an object so small that the smoothed mask stays below 0.5
    everywhere (a single pixel for sigma = 1) has no contour and gets perimeter 0.0;
    leave such objects out rather than using their shape index.

    Args:
        cell_img (np.ndarray): Binary image of the object (non-zero = object). The
            image is padded with background, so object pixels on its border count as
            boundary.
        sigma (float, optional): Width of the Gaussian in pixels, > 0. Defaults to 1.

    Returns:
        float: The estimated perimeter in pixel units.

    Raises:
        ValueError: If sigma is not positive.

    Examples:

    A disc of radius 40 (true perimeter 251.3):

    >>> y, x = np.mgrid[-50:51, -50:51]
    >>> round(calc_perimeter_smoothed(x**2 + y**2 <= 40**2), 1)
    251.0
    """
    _check_sigma(sigma)
    return _smoothed_perimeter_uncalibrated(cell_img, sigma) / _smoothed_calibration(
        float(sigma)
    )


def get_perimeter_estimator(
    neighbour_order: int = 8,
    method: Literal["convolution", "crofton", "smoothed"] = "convolution",
    sigma: float = 1.0,
) -> Callable[[np.ndarray, int], float]:
    """
    Create a perimeter estimator function.

    A perimeter estimator function estimates the perimeter of a cell in a field. It
    takes the field and the cell id as arguments and returns the estimated perimeter of
    the cell with the given id.

    Three methods are available:

    - ``"convolution"`` (default): for every pixel outside the cell, count the cell
      pixels within the neighbourhood of the given order, normalised by the count of a
      straight edge (``calc_xi_numerically``). Nearly independent of the orientation,
      but it underestimates the perimeter of objects that are small compared with the
      neighbourhood (radius ~3 pixels for order 8): by ~4 % for a disc of 28 pixels,
      ~10 % for 12 pixels, and more for wavy outlines.
    - ``"crofton"``: the Cauchy-Crofton estimate of ``calc_perimeter_crofton``. No
      systematic dependence on the object size, but it counts every step of a ragged
      outline (flipping 10 % of the boundary pixels of a disc lengthens it by ~12 %).
    - ``"smoothed"``: ``calc_perimeter_smoothed``, the curvature-corrected length of
      the contour of the mask smoothed with a Gaussian of width ``sigma``. Neither
      size dependent nor sensitive to ragged outlines; use it for objects of a few
      dozen pixels in segmented images (e.g. nuclei in microscopy images).

    Args:
        neighbour_order (int, optional): The neighbour order of the convolution
            method. Defaults to 8. Ignored by the other methods.
        method (str, optional): ``"convolution"``, ``"crofton"`` or ``"smoothed"``.
            Defaults to ``"convolution"``.
        sigma (float, optional): Width of the Gaussian of the smoothed method in
            pixels, > 0. Defaults to 1. Ignored by the other methods.

    Returns:
        Callable[[np.ndarray, int], float]: The perimeter estimator function.

    Raises:
        ValueError: If the method is unknown, or sigma is not positive for the
            smoothed method.
    """
    if method == "crofton":

        def calc_perimeter_crofton_cell(field: np.ndarray, cell_id: int) -> float:
            return calc_perimeter_crofton(crop_cell_shape(field, cell_id))

        return calc_perimeter_crofton_cell

    if method == "smoothed":
        _check_sigma(sigma)

        def calc_perimeter_smoothed_cell(field: np.ndarray, cell_id: int) -> float:
            return calc_perimeter_smoothed(crop_cell_shape(field, cell_id), sigma)

        return calc_perimeter_smoothed_cell

    if method != "convolution":
        raise ValueError(
            f"Unknown perimeter method {method!r}; use 'convolution', 'crofton' or "
            "'smoothed'"
        )

    mask = create_mask_procedurally(neighbour_order)
    correction = calc_xi_numerically(neighbour_order)

    def calc_perimeter(
        field: np.ndarray,
        cell_id: int,
    ):
        cell_img = crop_cell_shape(field, cell_id)
        convoluted = convolve2d(cell_img, mask, mode="full", boundary="fill")

        mx, my = mask.shape

        outline = convoluted
        outline[mx // 2 : -mx // 2 + 1, my // 2 : -my // 2 + 1] = np.where(
            cell_img != 0, 0, outline[mx // 2 : -mx // 2 + 1, my // 2 : -my // 2 + 1]
        )

        return np.sum(outline) / correction

    return calc_perimeter


def calc_area(
    field: np.ndarray,
    cell_id: int,
):
    return np.sum(field == cell_id)


def calc_shape_index(
    field: np.ndarray,
    cell_id: int,
    perimeter_estimator: Callable[[np.ndarray, int], float],
):
    perimeter = perimeter_estimator(field, cell_id)
    area = calc_area(field, cell_id)
    return perimeter / area**0.5
