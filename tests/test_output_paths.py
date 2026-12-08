"""The runners' default output files land somewhere writable, not a dead session dir."""
from pathlib import Path

import overnight
import run_final


def test_default_outputs_are_relative_and_gitignored():
    ignored = Path(".gitignore").read_text().split()
    for out in (run_final.OUT, overnight.OUT_JSON):
        assert not Path(out).is_absolute(), out
        assert out in ignored, out
