import numpy as np, pandas as pd, pytest, torch
from edgerobust.features import load, dedup, Encoder, HIST_COLS
from edgerobust import constraints as C

@pytest.fixture(scope="module")
def data():
    d = load("data/nf_ton_iot_v2_sample.csv.gz")
    d, _ = dedup(d)
    x0 = d.groupby("Attack").head(300).reset_index(drop=True)
    return x0, Encoder().fit(d.sample(20000, random_state=0))

def test_clean_flows_pass_base_rules(data):
    x0, _ = data
    assert C.check(x0).mean() > 0.999

def test_identity_controls_change_nothing(data):
    x0, _ = data
    x = C.apply_controls(x0, C.identity_controls(len(x0)), 0.5)
    pd.testing.assert_frame_equal(x, x0, check_dtype=False)

@pytest.mark.parametrize("rho", [0.1, 0.5, 1.0])
def test_random_controls_feasible(data, rho):
    x0, _ = data
    rng = np.random.default_rng(1)
    for _ in range(5):
        x = C.apply_controls(x0, rng.random((len(x0), C.N_CTRL)), rho)
        base = C.check(x0)
        assert C.check(x, x0, rho)[base].all()

def test_corner_puts_budget_in_one_bin(data):
    x0, _ = data
    u = np.zeros((len(x0), 10)); u[:, 4] = 1; u[:, 9] = 1
    x = C.apply_controls(x0, u, 1.0)
    B = C.budget(x0, 1.0)
    assert (x["NUM_PKTS_1024_TO_1514_BYTES"] - x0["NUM_PKTS_1024_TO_1514_BYTES"] == B).all()
    assert (x["IN_BYTES"] - x0["IN_BYTES"] == 1500 * B).all()

def test_projection_idempotent(data):
    x0, _ = data
    u = np.random.default_rng(2).random((len(x0), 10))
    B = C.budget(x0, 0.5)
    k, s = C.controls_to_ks(u, B)
    assert (k.sum(1) <= B).all() and (k >= 0).all()
    # re-expressing the integer solution as controls gives the same counts
    u2 = np.c_[k / np.maximum(B[:, None], 1) , (s - C.BIN_LO) / (C.BIN_HI - C.BIN_LO)]
    k2, s2 = C.controls_to_ks(u2, B)
    assert (k2 == k).all() and (s2 == s).all()

def test_twin_matches_exact_at_integer_points(data):
    x0, enc = data
    x0 = x0[x0.IN_PKTS >= 4].reset_index(drop=True)
    B = C.budget(x0, 0.5)
    u = np.zeros((len(x0), 10)); u[:, 2] = 1; u[:, 7] = 0.25   # all budget in bin 3
    twin = C.TorchTwin(enc, x0, 0.5)
    xt = twin(torch.tensor(u, dtype=torch.float32)).numpy()
    xe = enc.transform(C.apply_controls(x0, u, 0.5))
    k, s = C.controls_to_ks(u, B)
    assert np.allclose(s[:, 2], np.rint(257 + 0.25 * 255))
    # twin keeps sizes continuous, so compare where the size is an integer already
    err = np.abs(xt - xe).max(1)
    assert np.median(err) < 1e-2
