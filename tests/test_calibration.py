import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("calibration", Path(__file__).resolve().parents[1] / "scripts/calibration.py")
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)


def test_calibrated_vs_overconfident_probabilities():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, 20000)
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(z.size) < p).astype(int)
    good = cal.calib(y, p)
    assert abs(good["slope"] - 1) < 0.05 and abs(good["citl"]) < 0.05 and good["ece"] < 0.02
    over = cal.calib(y, 1 / (1 + np.exp(-2 * z)))          # logits doubled: too extreme
    assert abs(over["slope"] - 0.5) < 0.05
    shifted = cal.calib(y, 1 / (1 + np.exp(-(z + 1))))      # overall level too high
    assert abs(shifted["citl"] + 1) < 0.05
