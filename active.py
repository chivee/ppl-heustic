"""Compare an adaptive query plan with the unmodified upstream choose method."""
import json
import numpy as np

from planner import Planner, X
from queue_panel import panel, sim, SEEDS


def play(data, planner):
    menu = np.repeat(data["jobs"], 8, axis=0)
    bank = data["potential"].reshape(-1, 16, 2)
    actions, bills = [], []
    for start in range(0, len(menu), 128):
        jobs = menu[start:start+128]
        ids = np.arange(start, start + len(jobs))
        def observe(x, arm):
            return bank[ids, x, arm]
        policy, paid, order = planner.play(jobs, observe)
        assert np.array_equal(order[:, :2], jobs[:, :2])
        assert np.all(np.diff(np.sort(order, 1), axis=1) > 0)
        assert np.all((order[:, :, None] == jobs[:, None, :]).any(2))
        actions.append(policy)
        bills.append(paid)
    return np.vstack(actions).reshape(-1, 8, 16), np.concatenate(bills).reshape(-1, 8)


def evaluate(data, policy, paid):
    hold = data["hold"]
    cost = np.where(policy, hold[..., 1], hold[..., 0])
    unseen = ~(data["jobs"][:, :, None] == X).any(1)
    assert np.all(unseen.sum(1) == 8)
    return dict(unseen=(cost * unseen[:, None, :]).sum(2) / 8,
                paid=paid, total16=cost.sum(2) + paid)


def compare(data, planner):
    base = evaluate(data, ((data["masks"][:, :, None] >> X) & 1).astype(bool), data["paid"])
    model = evaluate(data, *play(data, planner))
    return base, model


def report(batch):
    data = panel(batch)
    base, model = compare(data, Planner(sim.OLD))
    n = len(data["jobs"])
    rng = np.random.default_rng(20260824 + batch)
    draw = rng.multinomial(n, np.ones(n)/n, 10000) / n
    def metric(name, weights):
        b, m = base[name] @ weights, model[name] @ weights
        return dict(choose=float(b.mean()), planner=float(m.mean()), saved=float((b-m).mean()),
                    ci95=np.quantile(draw @ (b-m), [.025, .975]).tolist())
    weights = dict(old=np.eye(8)[0], reverse=np.eye(8)[1], moved=np.eye(8)[2:].mean(0),
                   all=sim.weights)
    return dict(seed=SEEDS[batch-1], streams=n, scores={
        world: {name: metric(name, w) for name in base} for world, w in weights.items()})


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Run without -O")
    print(json.dumps([report(i) for i in (1, 2, 3)], indent=2, allow_nan=False))
