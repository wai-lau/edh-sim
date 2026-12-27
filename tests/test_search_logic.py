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


def test_base_model_search_has_no_draw_slot(monkeypatch):
    # Karsten's model has no card draw; only the full model opts in
    seen = _starts(monkeypatch, lambda: optimizer.optimize_commander(4))
    assert {len(s) for s in seen} == {8} and {sum(s) for s in seen} == {98}
    seen = _starts(monkeypatch, lambda: optimizer.optimize_commander(4, draw=True))
    assert {len(s) for s in seen} == {9}
