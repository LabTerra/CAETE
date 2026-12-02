import numpy as np

# TEST 1: Leaf aging and senescence

# Test one woody PLS with a 360-day leaf lifespan.
tleaf_days = 360
young_end = 60
mature_end = 300

# Leaf carbon stored by chronological age (kgC/m2).
leaf_age = np.zeros(tleaf_days, dtype=np.float64)


def update_leaf_age(growth=0.0, starvation=0.0):
    global leaf_age

    carbon_before = leaf_age.sum()

    # Leaves reaching their maximum age enter the litter.
    leaf_litter = leaf_age[-1]

    # Age existing leaves by one day.
    leaf_age[1:] = leaf_age[:-1].copy()

    # New leaves enter at age zero.
    leaf_age[0] = growth

    # Remove carbon from the oldest leaves first.
    remaining = starvation

    for age in range(tleaf_days - 1, -1, -1):
        removed = min(remaining, leaf_age[age])
        leaf_age[age] -= removed
        remaining -= removed

        if remaining <= 0.0:
            break

    actual_starvation = starvation - remaining

    # Check carbon conservation.
    assert np.isclose(
        leaf_age.sum(),
        carbon_before + growth - leaf_litter - actual_starvation
    )

    return leaf_litter


def get_cohorts():
    young = leaf_age[:young_end].sum()
    mature = leaf_age[young_end:mature_end].sum()
    old = leaf_age[mature_end:].sum()

    return young, mature, old


# Produce 1 kgC/m2 of new leaves on day zero.
update_leaf_age(growth=1.0)

# Track the same leaves for 360 days.
for day in range(1, 361):
    litter = update_leaf_age()

    if day in (59, 60, 299, 300, 359, 360):
        y, m, o = get_cohorts()

        print(
            f"Day {day:3d} | "
            f"Young: {y:.2f} | "
            f"Mature: {m:.2f} | "
            f"Old: {o:.2f} | "
            f"Litter: {litter:.2f}"
        )


# ~~~~~~~
# TEST 2: Starvation removes oldest leaves first.

leaf_age[:] = 0.0

# Three age groups with different carbon content.
leaf_age[20] = 0.3    # Young
leaf_age[150] = 0.4   # Mature
leaf_age[330] = 0.3   # Old

print("\nBefore starvation:", get_cohorts())

# Remove 0.5 kgC/m2 due to carbon deficit.
update_leaf_age(starvation=0.5)

print("After starvation:", get_cohorts())

young, mature, old = get_cohorts()

assert np.isclose(young, 0.3)
assert np.isclose(mature, 0.2)
assert np.isclose(old, 0.0)

print("Starvation test passed!")


# TEST 3: Continuous leaf production and age tracking

leaf_age[:] = 0.0

total_growth = 0.0
total_litter = 0.0

for day in range(500):
    growth = 0.01  # kgC/m2/day

    litter = update_leaf_age(growth=growth)

    total_growth += growth
    total_litter += litter

    assert np.isclose(
        leaf_age.sum() + total_litter,
        total_growth
    )

young, mature, old = get_cohorts()

print("\nTest 3: Continuous Leaf Production")
print(f"Young: {young:.4f}")
print(f"Mature: {mature:.4f}")
print(f"Old: {old:.4f}")
print(f"Total leaf C: {leaf_age.sum():.4f}")
print(f"Total litter: {total_litter:.4f}")

assert np.isclose(young, 0.60)
assert np.isclose(mature, 2.40)
assert np.isclose(old, 0.60)
assert np.isclose(total_litter, 1.40)

print("Continuous leaf production test passed!")