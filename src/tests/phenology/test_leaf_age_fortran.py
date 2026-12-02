
import numpy as np
from caete_module import alloc3

# Hypothetical woody PLS with a leaf longevity of 360 days.
limits = np.array([60, 240, 360], dtype=np.int32)
history = np.zeros(360, dtype=np.float64)


def advance(growth=0.0, starvation=0.0):
    return alloc3.advance_leaf_age_cohorts(
        history, limits, growth, starvation
    )


# TEST 1: Chronological transitions and senescence.
for day in range(1, 362):
    cohorts, litter = advance(growth=1.0 if day == 1 else 0.0)

    if day == 60:
        assert np.allclose(cohorts, [1.0, 0.0, 0.0])
    elif day == 61:
        assert np.allclose(cohorts, [0.0, 1.0, 0.0])
    elif day == 240:
        assert np.allclose(cohorts, [0.0, 1.0, 0.0])
    elif day == 241:
        assert np.allclose(cohorts, [0.0, 0.0, 1.0])
    elif day == 360:
        assert np.allclose(cohorts, [0.0, 0.0, 1.0])
    elif day == 361:
        assert np.isclose(litter, 1.0)
        assert np.isclose(sum(cohorts), 0.0)

print("TEST 1 PASSED: Chronological transitions and senescence")


# TEST 2: Oldest-first starvation.
history[:] = 0.0
history[19] = 0.3
history[149] = 0.4
history[329] = 0.3

cohorts, litter = advance(starvation=0.5)

assert np.allclose(cohorts, [0.3, 0.2, 0.0])
assert np.isclose(litter, 0.0)
assert np.isclose(history.sum(), 0.5)

print("TEST 2 PASSED: Oldest-first starvation")


# TEST 3: Daily carbon conservation.
history[:] = 0.0
total_growth = 0.0
total_litter = 0.0

for day in range(500):
    cohorts, litter = advance(growth=0.01)
    total_growth += 0.01
    total_litter += litter

    assert np.isclose(history.sum(), sum(cohorts))
    assert np.isclose(total_growth, history.sum() + total_litter)

assert np.allclose(cohorts, [0.6, 1.8, 1.2])
assert np.isclose(total_litter, 1.4)

print("TEST 3 PASSED: Continuous production and carbon conservation")
print("ALL LEAF AGE TESTS PASSED")