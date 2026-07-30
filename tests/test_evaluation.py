from cirfeat.evaluation import stable_condition_seed


def test_condition_seed_is_profile_order_independent() -> None:
    first = stable_condition_seed(0, 17, "gaussian_noise", 5)
    second = stable_condition_seed(0, 17, "gaussian_noise", 5)
    assert first == second


def test_condition_seed_separates_conditions() -> None:
    seeds = {
        stable_condition_seed(0, 17, "gaussian_noise", 5),
        stable_condition_seed(0, 17, "gaussian_noise", 4),
        stable_condition_seed(0, 17, "poisson_noise", 5),
        stable_condition_seed(0, 18, "gaussian_noise", 5),
        stable_condition_seed(1, 17, "gaussian_noise", 5),
    }
    assert len(seeds) == 5
