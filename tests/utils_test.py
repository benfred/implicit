import numpy as np

from implicit.utils import check_random_state


def test_check_random_state_accepts_random_state():
    # RandomState is documented as supported; it used to crash with
    # AttributeError: 'RandomState' object has no attribute 'rand_int'.
    rng = check_random_state(np.random.RandomState(42))
    assert isinstance(rng, np.random.Generator)

    # The seed is drawn from the passed RandomState, so equal RandomStates
    # produce equal Generators.
    first = check_random_state(np.random.RandomState(42)).random()
    second = check_random_state(np.random.RandomState(42)).random()
    assert first == second


def test_check_random_state_other_inputs():
    assert isinstance(check_random_state(42), np.random.Generator)
    assert isinstance(check_random_state(np.random.default_rng(42)), np.random.Generator)
    assert isinstance(check_random_state(None), np.random.Generator)
