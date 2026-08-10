import numpy as np
import pytest

from _skimage2.util.compare import compare_images
from _skimage2._shared._warnings import expected_warnings


def test_compare_images_int64_matches_float():
    # Regression test for #7331: integer matrices used to be scaled by
    # their full dtype range before comparison, so float ones vs. int64
    # ones reported a large false difference instead of zero.
    mat_float = np.ones((2, 2), dtype=np.float64)
    mat_int = np.ones((2, 2), dtype=np.int64)
    with expected_warnings(['64-bit integers']):
        result = compare_images(mat_float, mat_int, method='diff')
    np.testing.assert_array_equal(result, np.zeros((2, 2)))


def test_compare_images_issue_7331_list_repro():
    # Exact reproduction from #7331: float lists vs bare integer lists
    # through img_as_float32, then compare_images.
    from _skimage2.util import img_as_float32

    mat_a = img_as_float32([[1.0, 1.0], [1.0, 1.0]])
    with expected_warnings(['64-bit integers']):
        mat_b = img_as_float32([[1, 1], [1, 1]])
    mat_c = compare_images(mat_a, mat_b, method='diff')
    assert mat_a[0, 0] == 1.0
    assert mat_b[0, 0] == 1.0
    np.testing.assert_array_equal(mat_c, np.zeros((2, 2)))


def test_compare_images_array_like():
    list0 = [[1.0, 1.0], [1.0, 1.0]]
    list1 = [[1.0, 1.0], [1.0, 1.0]]
    result = compare_images(list0, list1, method='diff')
    np.testing.assert_array_equal(result, np.zeros((2, 2)))


def test_compare_images_ValueError_shape():
    img1 = np.zeros((10, 10), dtype=np.uint8)
    img2 = np.zeros((10, 1), dtype=np.uint8)
    with pytest.raises(ValueError):
        compare_images(img1, img2)


def test_compare_images_ValueError_args():
    a = np.ones((10, 10)) * 3
    b = np.zeros((10, 10))
    with pytest.raises(ValueError):
        compare_images(a, b, method="unknown")


def test_compare_images_diff():
    img1 = np.zeros((10, 10), dtype=np.uint8)
    img1[3:8, 3:8] = 255
    img2 = np.zeros_like(img1)
    img2[3:8, 0:8] = 255
    expected_result = np.zeros_like(img1, dtype=np.float64)
    expected_result[3:8, 0:3] = 1
    result = compare_images(img1, img2, method='diff')
    np.testing.assert_array_equal(result, expected_result)


def test_compare_images_blend():
    img1 = np.zeros((10, 10), dtype=np.uint8)
    img1[3:8, 3:8] = 255
    img2 = np.zeros_like(img1)
    img2[3:8, 0:8] = 255
    expected_result = np.zeros_like(img1, dtype=np.float64)
    expected_result[3:8, 3:8] = 1
    expected_result[3:8, 0:3] = 0.5
    result = compare_images(img1, img2, method='blend')
    np.testing.assert_array_equal(result, expected_result)


def test_compare_images_checkerboard_default():
    img1 = np.zeros((2**4, 2**4), dtype=np.uint8)
    img2 = np.full(img1.shape, fill_value=255, dtype=np.uint8)
    res = compare_images(img1, img2, method='checkerboard')
    # fmt: off
    exp_row1 = np.array([0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1., 1.])
    exp_row2 = np.array([1., 1., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0.])
    # fmt: on
    for i in (0, 1, 4, 5, 8, 9, 12, 13):
        np.testing.assert_array_equal(res[i, :], exp_row1)
    for i in (2, 3, 6, 7, 10, 11, 14, 15):
        np.testing.assert_array_equal(res[i, :], exp_row2)


def test_compare_images_checkerboard_tuple():
    img1 = np.zeros((2**4, 2**4), dtype=np.uint8)
    img2 = np.full(img1.shape, fill_value=255, dtype=np.uint8)
    res = compare_images(img1, img2, method='checkerboard', n_tiles=(4, 8))
    exp_row1 = np.array(
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    )
    exp_row2 = np.array(
        [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    )
    for i in (0, 1, 2, 3, 8, 9, 10, 11):
        np.testing.assert_array_equal(res[i, :], exp_row1)
    for i in (4, 5, 6, 7, 12, 13, 14, 15):
        np.testing.assert_array_equal(res[i, :], exp_row2)
