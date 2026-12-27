import numpy as np

import mulligan
from sim_core import simulate_deck

DECK = np.array([6, 12, 13, 0, 13, 8, 7, 39], dtype=np.int64)


def test_solve_runs_and_values_fall_with_each_mulligan():
    res = mulligan.solve(DECK, 4, 7, n_hands=40, n_games=300)
    v = res["V"]
    assert v[1] >= v[2] >= v[3] >= v[4] > 0
    m, _ = simulate_deck(DECK, 4, 20_000, 1)
    assert abs(v[1] - m) < 0.15 * m          # same scale as whole games
