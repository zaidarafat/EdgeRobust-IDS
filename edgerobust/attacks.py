"""Feasible evasion attacks (goal: a malicious flow classified BENIGN).

cpgd      white-box gradient attack in control space through the torch twin
          (for quantised models gradients pass the rounding by STE = BPDA);
          candidates are checked after exact projection, per-flow best kept.
transfer  cpgd against a source model (the uncompressed parent), replayed.
blackbox  hard-label random search over the controls with a query budget;
          applies to every model, trees included.
The headline is the per-flow worst case over the attacks that apply.
"""
import numpy as np
import torch

from .constraints import N_CTRL, TorchTwin, apply_controls, identity_controls


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cpgd(net, enc, x0, benign, rho, steps=60, restarts=4, lr=0.2, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x0)
    twin = TorchTwin(enc, x0, rho)
    best_u, best_ok = identity_controls(n), np.zeros(n, bool)
    best_m = np.full(n, -np.inf)

    @torch.no_grad()
    def consider(u):
        lg = net(torch.as_tensor(enc.transform(apply_controls(x0, u, rho)))).numpy()
        ok = lg.argmax(1) == benign
        m = lg[:, benign] - np.delete(lg, benign, 1).max(1)
        take = (ok & ~best_ok) | ((ok == best_ok) & (m > best_m))
        best_u[take], best_ok[take], best_m[take] = u[take], ok[take], m[take]

    full = np.c_[np.ones((n, 5)), np.full((n, 5), 0.5)]
    starts = [full] + [rng.random((n, N_CTRL)) for _ in range(restarts - 1)]
    for u0 in starts:
        consider(u0)
        z = torch.tensor(_logit(u0), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([z], lr=lr)
        for s in range(steps):
            lg = net(twin(torch.sigmoid(z)))
            other = lg.clone(); other[:, benign] = -1e9
            loss = torch.clamp(other.max(1).values - lg[:, benign], min=-2.0).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            if (s + 1) % 10 == 0:
                consider(torch.sigmoid(z).detach().numpy())
    return best_u


CORNERS = np.array([[0, 0, 0, 0, 1] + [1] * 5, [1, 0, 0, 0, 0] + [0] * 5, [1, 1, 1, 1, 1] + [0.5] * 5,
                    [0, 0, 0, 0, 1] + [0] * 5, [1, 0, 0, 0, 0] + [1] * 5, [0, 0, 1, 0, 0] + [0.5] * 5,
                    [0, 1, 0, 0, 0] + [0.5] * 5, [0, 0, 0, 1, 0] + [0.5] * 5], float)


def blackbox(predict_fn, enc, x0, benign, rho, queries=200, seed=0):
    """predict_fn: encoded matrix -> labels. Returns the controls used."""
    rng = np.random.default_rng(seed)
    u_best = identity_controls(len(x0))
    done = predict_fn(enc.transform(x0)) == benign
    for q in range(queries):
        todo = np.where(~done)[0]
        if len(todo) == 0:
            break
        u = np.repeat(CORNERS[q][None], len(todo), 0) if q < len(CORNERS) else rng.random((len(todo), N_CTRL))
        hit = predict_fn(enc.transform(apply_controls(x0.iloc[todo], u, rho))) == benign
        u_best[todo[hit]] = u[hit]
        done[todo[hit]] = True
    return u_best


def evaded(predict_fn, enc, x0, u, benign, rho):
    return predict_fn(enc.transform(apply_controls(x0, u, rho))) == benign


def make_adv(enc, frame, X, y, benign, rho, steps=10, lr=0.25, seed=0):
    """Adversarial-training hook for models.train: replaces the malicious
    rows of a batch by in-loop feasible adversarial versions (signed steps
    in control space through the twin, then exact projection)."""
    rng = np.random.default_rng(seed)

    def adv(b, net):
        out = torch.as_tensor(X[b]).clone()
        mal = np.where(y[b] != benign)[0]
        if len(mal) == 0:
            return out
        x0 = frame.iloc[b[mal]].reset_index(drop=True)
        twin = TorchTwin(enc, x0, rho)
        z = torch.tensor(_logit(rng.random((len(mal), N_CTRL))), dtype=torch.float32, requires_grad=True)
        was = net.training; net.eval()
        for _ in range(steps):
            lg = net(twin(torch.sigmoid(z)))
            other = lg.clone(); other[:, benign] = -1e9
            loss = (other.max(1).values - lg[:, benign]).sum()
            g, = torch.autograd.grad(loss, z)
            z = (z - lr * g.sign()).detach().requires_grad_(True)
        net.train(was)
        u = torch.sigmoid(z).detach().numpy()
        out[mal] = torch.as_tensor(enc.transform(apply_controls(x0, u, rho)))
        return out
    return adv
