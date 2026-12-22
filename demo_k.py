"""Synthetic example. Run from any directory with NumPy installed."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments/02_hmm_act"))
from ema_I_72 import predict, GRID

states = np.array([0, 0, 1, 1, 1, 0, 0])
weights = np.array([0.90787072, 0.72811190])
# Columns correspond to target (unused), ACT E, expert 0 and expert 1.
y = np.zeros((len(states), 4, 20))
y[:, 1, [9, 19]] = [0.2, 0.4]
y[:, 3, :] = 1.0  # With experts 0 and 1, pose channel 0 reveals the weight.
out = dict(predict(y, states, None, weights, ["I", "K3"]))
np.testing.assert_allclose(out["K3"][:, [9, 19]], y[:, 1, [9, 19]])
np.testing.assert_allclose(out["I"][:, 0], weights[states])
np.testing.assert_allclose(GRID["K3"], 0.15)
expected = weights[states[0]]
print("anchor state   I_raw  K3_ema  jaw_L  jaw_R")
for i, s in enumerate(states):
    expected = 0.85 * expected + 0.15 * weights[s]
    a = out["K3"][i]
    np.testing.assert_allclose(a[0], expected)
    print(f"{i:6} {s:5} {out['I'][i,0]:7.4f} {a[0]:7.4f} {a[9]:6.2f} {a[19]:6.2f}")
print("PASS: synthetic fusion and jaw checks")
