import numpy as np

from sim_core import deck_drawstats


def test_counts_casts_that_also_draw_a_draw_card():
    """Half lands, half draw cards, no drops, an MV-6 commander: on turns 1-5 nothing
    else is castable, so almost every turn casts a draw card -- including the turns
    whose own draw, or whose X cards, bring another one into hand."""
    deck = np.array([0, 0, 0, 0, 0, 0, 0, 49, 49], dtype=np.int64)
    n = 2000
    hist = deck_drawstats(deck, 6, n, 1, 5, True, False, 1.0e9)
    assert hist.sum() / n > 4.0
