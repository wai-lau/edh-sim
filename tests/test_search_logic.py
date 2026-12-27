"""Search logic on a fake, noise-free simulator (no Monte Carlo)."""
import numpy as np

import optimizer

BEST = np.array([6, 12, 13, 0, 13, 8, 7, 39], dtype=np.int64)


def test_move_or_stay_is_decided_on_shared_batches(monkeypatch):
    """Every later batch is luckier than the one before. The start deck is the true
    optimum, so a search that compares decks on the same batches never leaves it."""
    batches = []

    def fake(deck, mv, n, seed, *rest):
        if seed not in batches:
            batches.append(seed)
        return 5.0 * batches.index(seed) - np.abs(deck - BEST).sum(), 0.0

    monkeypatch.setattr(optimizer, "simulate_deck", fake)
    best, _ = optimizer.local_search(4, BEST, base_seed=1, max_sims=50_000,
                                     sim_start=10_000, sim_step=5_000,
                                     switch_star=10 ** 9)
    assert best.tolist() == BEST.tolist()


def test_far_start_still_reaches_the_optimum(monkeypatch):
    """run_final's cheap settings, from a start 25 single-card swaps away. A search
    that gives up after a fixed number of steps returns a half-way deck."""
    monkeypatch.setattr(optimizer, "simulate_deck",
                        lambda deck, mv, n, seed, *rest: (-np.abs(deck - BEST).sum(), 0.0))
    start = BEST + np.array([-6, -12, 7, 10, -7, 8, 0, 0], dtype=np.int64)
    best, _ = optimizer.local_search(4, start, base_seed=1, max_sims=35_000,
                                     sim_start=12_000, sim_step=12_000,
                                     switch_star=10 ** 9)
    assert best.tolist() == BEST.tolist()


def _starts(monkeypatch, run):
    seen = []

    def fake_search(mv, start, base_seed, **kw):
        seen.append(tuple(int(x) for x in start))
        return start, 0.0

    monkeypatch.setattr(optimizer, "local_search", fake_search)
    monkeypatch.setattr(optimizer, "simulate_deck", lambda *a: (0.0, 0.0))
    run()
    return seen


def test_restarts_use_every_start_variation(monkeypatch):
    # base + one extra card in each of the 8 non-land slots
    seen = _starts(monkeypatch, lambda: optimizer.optimize_precise(
        4, 7, optimizer.START_DECKS[4], n_restarts=16))
    assert len(set(seen)) == 9


def test_base_model_search_has_no_draw_slot(monkeypatch):
    # Karsten's model has no card draw; only the full model opts in
    seen = _starts(monkeypatch, lambda: optimizer.optimize_commander(4))
    assert {len(s) for s in seen} == {8} and {sum(s) for s in seen} == {98}
    seen = _starts(monkeypatch, lambda: optimizer.optimize_commander(4, draw=True))
    assert {len(s) for s in seen} == {9}
