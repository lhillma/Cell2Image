from typing import Callable, Literal

import numpy as np
from numba import njit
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
    few percent for objects of a few dozen pixels).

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


def get_perimeter_estimator(
    neighbour_order: int = 8,
    method: Literal["convolution", "crofton"] = "convolution",
) -> Callable[[np.ndarray, int], float]:
    """
    Create a perimeter estimator function.

    A perimeter estimator function estimates the perimeter of a cell in a field. It
    takes the field and the cell id as arguments and returns the estimated perimeter of
    the cell with the given id.

    Two methods are available:

    - ``"convolution"`` (default): for every pixel outside the cell, count the cell
      pixels within the neighbourhood of the given order, normalised by the count of a
      straight edge (``calc_xi_numerically``). Nearly independent of the orientation,
      but it underestimates the perimeter of objects that are small compared with the
      neighbourhood (radius ~3 pixels for order 8): by ~4 % for a disc of 28 pixels,
      ~10 % for 12 pixels, and more for wavy outlines.
    - ``"crofton"``: the Cauchy-Crofton estimate of ``calc_perimeter_crofton``. No
      systematic dependence on the object size; use it when the objects are only a few
      dozen pixels large (e.g. nuclei in microscopy images).

    Args:
        neighbour_order (int, optional): The neighbour order of the convolution
            method. Defaults to 8. Ignored by the Crofton method.
        method (str, optional): ``"convolution"`` or ``"crofton"``. Defaults to
            ``"convolution"``.

    Returns:
        Callable[[np.ndarray, int], float]: The perimeter estimator function.
    """
    if method == "crofton":

        def calc_perimeter_crofton_cell(field: np.ndarray, cell_id: int) -> float:
            return calc_perimeter_crofton(crop_cell_shape(field, cell_id))

        return calc_perimeter_crofton_cell

    if method != "convolution":
        raise ValueError(
            f"Unknown perimeter method {method!r}; use 'convolution' or 'crofton'"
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
