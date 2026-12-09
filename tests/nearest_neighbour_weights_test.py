import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_matrix

from implicit.nearest_neighbours import bm25_weight, normalize, tfidf_weight

COUNTS = np.array([[4.0, 2.0, 0.0], [0.0, 0.0, 2.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]])
OPERATIONS = [
    pytest.param(tfidf_weight, {}, id="tfidf"),
    pytest.param(normalize, {}, id="normalize"),
    pytest.param(bm25_weight, {}, id="bm25-default"),
    pytest.param(bm25_weight, {"K1": 1.2, "B": 0.75}, id="bm25-custom"),
]


def duplicate_counts(format):
    data = np.array([1.0, 3.0, 2.0, 2.0, 1.0, 4.0])
    columns = np.array([0, 0, 1, 2, 1, 1])
    if format == "coo":
        return coo_matrix((data, (np.array([0, 0, 0, 1, 2, 2]), columns)), shape=COUNTS.shape)
    return csr_matrix((data, columns, np.array([0, 3, 4, 6, 6])), shape=COUNTS.shape)


def counts_with_stored_zeros(format):
    data = np.array([4.0, 2.0, 2.0, 5.0, 0.0, 0.0, 0.0])
    columns = np.array([0, 1, 2, 1, 0, 1, 2])
    if format == "coo":
        return coo_matrix((data, (np.array([0, 0, 1, 2, 3, 3, 3]), columns)), shape=COUNTS.shape)
    return csr_matrix((data, columns, np.array([0, 2, 3, 4, 7])), shape=COUNTS.shape)


def storage_snapshot(matrix):
    arrays = (
        (matrix.data, matrix.row, matrix.col)
        if matrix.format == "coo"
        else (
            matrix.data,
            matrix.indices,
            matrix.indptr,
        )
    )
    return tuple(array.copy() for array in arrays)


def assert_storage_unchanged(matrix, before):
    after = storage_snapshot(matrix)
    for original, actual in zip(before, after):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize("operation, kwargs", OPERATIONS)
@pytest.mark.parametrize("format", ["coo", "csr"])
def test_duplicate_coordinates_do_not_change_weights(operation, kwargs, format):
    matrix = duplicate_counts(format)
    assert not matrix.has_canonical_format
    np.testing.assert_array_equal(matrix.toarray(), COUNTS)
    original_storage = storage_snapshot(matrix)
    expected = operation(csr_matrix(COUNTS), **kwargs).toarray()

    actual = operation(matrix, **kwargs)

    assert isinstance(actual, coo_matrix)
    assert_storage_unchanged(matrix, original_storage)
    np.testing.assert_allclose(actual.toarray(), expected)


@pytest.mark.parametrize("operation, kwargs", OPERATIONS)
@pytest.mark.parametrize("format", ["coo", "csr"])
def test_stored_zeros_do_not_change_weights(operation, kwargs, format):
    matrix = counts_with_stored_zeros(format)
    assert matrix.nnz > np.count_nonzero(COUNTS)
    np.testing.assert_array_equal(matrix.toarray(), COUNTS)
    original_storage = storage_snapshot(matrix)
    expected = operation(csr_matrix(COUNTS), **kwargs).toarray()

    actual = operation(matrix, **kwargs)

    assert isinstance(actual, coo_matrix)
    assert_storage_unchanged(matrix, original_storage)
    np.testing.assert_allclose(actual.toarray(), expected)


@pytest.mark.parametrize("operation, kwargs", OPERATIONS)
def test_canonical_weights_keep_their_existing_values(operation, kwargs):
    if operation is normalize:
        expected = np.array([[2 / np.sqrt(5), 1 / np.sqrt(5), 0], [0, 0, 1], [0, 1, 0], [0, 0, 0]])
    elif operation is tfidf_weight:
        expected = np.array(
            [
                [2 * np.log(2), np.sqrt(2) * np.log(4 / 3), 0],
                [0, 0, np.sqrt(2) * np.log(2)],
                [0, np.sqrt(5) * np.log(4 / 3), 0],
                [0, 0, 0],
            ]
        )
    else:
        k1, b = kwargs.get("K1", 100), kwargs.get("B", 0.8)
        # Four documents have lengths 6, 2, 5 and 0; the mean is 13/4.
        lengths = [(1 - b) + b * ratio for ratio in (24 / 13, 8 / 13, 20 / 13)]
        expected = np.array(
            [
                [
                    4 * (k1 + 1) / (k1 * lengths[0] + 4) * np.log(2),
                    2 * (k1 + 1) / (k1 * lengths[0] + 2) * np.log(4 / 3),
                    0,
                ],
                [0, 0, 2 * (k1 + 1) / (k1 * lengths[1] + 2) * np.log(2)],
                [0, 5 * (k1 + 1) / (k1 * lengths[2] + 5) * np.log(4 / 3), 0],
                [0, 0, 0],
            ]
        )

    actual = operation(csr_matrix(COUNTS), **kwargs)

    assert isinstance(actual, coo_matrix)
    np.testing.assert_allclose(actual.toarray(), expected)


@pytest.mark.parametrize("operation, kwargs", OPERATIONS)
def test_only_stored_zeros_still_represent_a_zero_matrix(operation, kwargs):
    matrix = coo_matrix((np.zeros(3), ([0, 1, 3], [0, 1, 2])), shape=COUNTS.shape)
    original_storage = storage_snapshot(matrix)

    actual = operation(matrix, **kwargs)

    assert_storage_unchanged(matrix, original_storage)
    np.testing.assert_array_equal(actual.toarray(), np.zeros_like(COUNTS))


@pytest.mark.parametrize("operation, kwargs", OPERATIONS)
def test_matrix_without_stored_entries_keeps_its_shape(operation, kwargs):
    matrix = coo_matrix(COUNTS.shape)

    actual = operation(matrix, **kwargs)

    assert actual.shape == COUNTS.shape
    assert actual.nnz == 0
    np.testing.assert_array_equal(actual.toarray(), np.zeros_like(COUNTS))


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_empty_bm25_weights_keep_their_float64_dtype(dtype):
    matrix = coo_matrix(COUNTS.shape, dtype=dtype)

    actual = bm25_weight(matrix)

    assert actual.dtype == np.dtype(np.float64)
    assert matrix.dtype == np.dtype(dtype)
    assert actual.shape == matrix.shape
    assert actual.nnz == 0
