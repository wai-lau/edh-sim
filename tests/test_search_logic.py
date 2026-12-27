"""Search logic on a fake, noise-free simulator (no Monte Carlo)."""
import optimizer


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
