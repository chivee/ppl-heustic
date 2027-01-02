"""Reconstruct the arm choices on data available before the median-only search."""

import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from carry.policy import Smooth
from carry.study import ROOT
from causes import world
from pressure.model import Always
from pressure.study import tape


class Scale(Always):
    power = 0.4

    def _act_one(self, obs, step):
        u = super()._act_one(obs, step)
        if self.active and self.relax and self.load < 0.97:
            self.command = u * max(0.8, self.load) ** self.power
            return self.command.copy()
        return u


class Persist(Scale):
    power = 0.22

    def _begin(self, o):
        super()._begin(o)
        self.keep = False

    def _response(self, o, step):
        super()._response(o, step)
        if self.relax and self.load < 0.945:
            self.keep = True
        if not self.quiet or self.load > 0.98:
            self.keep = False
        if self.keep:
            self.relax = True


class Strong(Persist):
    power = 0.47


class Timeout(Scale):
    def _response(self, o, step):
        super()._response(o, step)
        if self.free and step - self.mass.last > 80:
            self.free = self.relax = False


def run(task):
    spec, cls = task
    act = cls().start()
    toggles = 0
    previous = False

    def watch(o, t):
        nonlocal toggles, previous
        action = act(o, t)
        now = bool(act.__self__.relax)
        toggles += now != previous
        previous = now
        return action

    switch = spec if spec["mass_scale"] != 1 or spec["friction_scale"] != 1 else None
    inputs = tape(spec), np.zeros(1000, dtype=bool), {}, switch
    with patch.object(world, "controller", return_value=watch):
        r = world.simulate("dev", spec["seed"], inputs)
    return {**r, "switches": toggles}


if __name__ == "__main__":
    source = ROOT.parent / "pressure/results/trials.jsonl"
    data = [json.loads(line) for line in source.read_text().splitlines()]
    with ProcessPoolExecutor(2) as pool:
        for group in ("unload", "heavier", "surface", "stable"):
            rows = [r for r in data if r["spec"]["family"] == group]
            arms = [Always, Scale, Persist, Strong, Smooth]
            if group != "unload":
                rows = [r for r in rows if r["rows"]["always"]["applied"] > 0][:14]
                arms = [Always, Timeout, Smooth]
            scores = {}
            for cls in arms:
                scores[cls.__name__] = list(pool.map(run, [(r["spec"], cls) for r in rows]))
            for i, row in enumerate(rows):
                result = {name: values[i] for name, values in scores.items()}
                for k in ("score", "steps"):
                    if result["Always"][k] != row["rows"]["always"][k]:
                        raise ValueError("development replay changed")
                print(
                    json.dumps({"family": group, "seed": row["spec"]["seed"], "rows": result}),
                    flush=True,
                )
