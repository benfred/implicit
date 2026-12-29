import unittest

import numpy as np
from numpy.testing import assert_array_equal
from scipy.sparse import csr_matrix

from implicit.cpu.als import AlternatingLeastSquares


class RecordingGenerator(np.random.Generator):
    """Keep track of the arrays allocated by the random number generator."""

    def __init__(self, seed):
        super().__init__(np.random.PCG64(seed))
        self.arrays = []

    def random(self, *args, **kwargs):
        array = super().random(*args, **kwargs)
        self.arrays.append(array)
        return array


class ALSInitializationTest(unittest.TestCase):
    def test_initialization_scales_random_arrays_in_place(self):
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                rng = RecordingGenerator(42)
                model = AlternatingLeastSquares(
                    factors=4, dtype=dtype, iterations=0, use_native=False, random_state=rng
                )
                model.fit(csr_matrix((7, 3), dtype=np.float32), show_progress=False)

                self.assertEqual(len(rng.arrays), 2)
                self.assertIs(model.user_factors, rng.arrays[0])
                self.assertIs(model.item_factors, rng.arrays[1])

                reference = np.random.default_rng(42)
                assert_array_equal(model.user_factors, reference.random((7, 4), dtype=dtype) * 0.01)
                assert_array_equal(model.item_factors, reference.random((3, 4), dtype=dtype) * 0.01)

    def test_initialization_preserves_existing_factors(self):
        for existing in ("user_factors", "item_factors"):
            with self.subTest(existing=existing):
                rng = RecordingGenerator(42)
                model = AlternatingLeastSquares(
                    factors=4, iterations=0, use_native=False, random_state=rng
                )
                shape = (7, 4) if existing == "user_factors" else (3, 4)
                factors = np.ones(shape, dtype=np.float32)
                setattr(model, existing, factors)
                interactions = csr_matrix((7, 3), dtype=np.float32)

                model.fit(interactions, show_progress=False)
                self.assertIs(getattr(model, existing), factors)
                assert_array_equal(factors, np.ones(shape, dtype=np.float32))
                self.assertEqual(len(rng.arrays), 1)

                users, items = model.user_factors, model.item_factors
                users_before, items_before = users.copy(), items.copy()
                model.fit(interactions, show_progress=False)
                self.assertIs(model.user_factors, users)
                self.assertIs(model.item_factors, items)
                assert_array_equal(model.user_factors, users_before)
                assert_array_equal(model.item_factors, items_before)
                self.assertEqual(len(rng.arrays), 1)
