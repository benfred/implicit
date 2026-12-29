import unittest

import numpy as np
import pytest
from recommender_base_test import RecommenderBaseTestMixin
from scipy.sparse import csr_matrix

import implicit


class BM25Test(unittest.TestCase, RecommenderBaseTestMixin):
    def _get_model(self):
        return implicit.nearest_neighbours.BM25Recommender(K=50)


class TFIDFTest(unittest.TestCase, RecommenderBaseTestMixin):
    def _get_model(self):
        return implicit.nearest_neighbours.TFIDFRecommender(K=50)


class CosineTest(unittest.TestCase, RecommenderBaseTestMixin):
    def _get_model(self):
        return implicit.nearest_neighbours.CosineRecommender(K=50)


@pytest.mark.parametrize("items", [[2, 1], (2, 1), np.array([2, 1])])
def test_similar_items_with_selected_candidates(items):
    model = implicit.nearest_neighbours.ItemItemRecommender()
    model.similarity = csr_matrix([[1.0, 0.7, 0.0], [0.7, 1.0, 0.0], [0.0, 0.0, 1.0]])
    # Item 2 is in the catalog but is missing from item 0's sparse row.
    ids, scores = model.similar_items(0, N=2, items=items)
    np.testing.assert_array_equal(ids, [1, 2])
    np.testing.assert_allclose(scores, [0.7, -np.finfo(scores.dtype).max])

    batch_ids, batch_scores = model.similar_items([0, 2], N=2, items=items)
    np.testing.assert_array_equal(batch_ids, [[1, 2], [2, 1]])
    np.testing.assert_allclose(batch_scores[0], scores)


@pytest.mark.parametrize("invalid", [-1, 3])
def test_similar_items_rejects_out_of_catalog_candidates(invalid):
    model = implicit.nearest_neighbours.ItemItemRecommender()
    model.similarity = csr_matrix(np.eye(3))
    with pytest.raises(IndexError, match="itemids"):
        model.similar_items(0, N=2, items=np.array([0, invalid]))


def test_all_pairs_knn():
    counts = csr_matrix(
        [
            [5, 1, 0, 9, 0, 0],
            [0, 2, 1, 1, 0, 0],
            [7, 0, 3, 0, 0, 0],
            [1, 8, 0, 0, 0, 0],
            [0, 0, 4, 4, 0, 0],
            [0, 3, 0, 0, 0, 2],
            [0, 0, 0, 0, 6, 0],
        ],
        dtype=np.float64,
    )
    counts = implicit.nearest_neighbours.tfidf_weight(counts).tocsr()

    # compute all neighbours using matrix dot product
    all_neighbours = counts.T.dot(counts).tocsr()
    K = 3
    knn = implicit.nearest_neighbours.all_pairs_knn(counts, K, show_progress=False).tocsr()

    for rowid in range(counts.shape[1]):
        # make sure values match
        for colid, data in zip(knn[rowid].indices, knn[rowid].data):
            assert pytest.approx(all_neighbours[rowid, colid]) == data

        # make sure top K selected
        row = all_neighbours[rowid]
        assert set(knn[rowid].indices) == set(
            colid for colid, _ in sorted(zip(row.indices, row.data), key=lambda x: -x[1])[:K]
        )
