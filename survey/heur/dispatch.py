"""One Dispatch policy for all regimes. No access to stage, seed or future jobs."""

from math import exp


class Policy:
    draws = 16

    def __init__(self):
        self.done = 0
        self.work = 0
        self.multiple = False
        self.known = {}
        self.state = 17
        self.plan = []

    def draw(self, n):
        # Internal Monte Carlo stream, independent of the simulator.
        self.state = self.state * 48271 % 2147483647
        return self.state * n // 2147483647

    def act(self, obs):
        now, prev = obs["time"], obs["current_family"]
        jobs = []
        for j in obs["jobs"]:
            family = j["family"]
            if prev >= 0:
                if self.known.get((prev, family), 7 if prev != family else 0) != j["setup"]:
                    self.plan = []
                self.known[prev, family] = j["setup"]
            self.multiple |= family != 0 or j["setup"] > 0
            jobs.append((j["p"], j["d"], j["w"], family, j["r"], j["id"]))
        missing = 22 - self.done - len(jobs)
        if len(jobs) == 1:
            first = jobs[0][-1]
        elif missing:
            first = self.forecast(jobs, now, prev, missing)
        elif self.plan:
            first = self.plan.pop()
        else:
            # With one family solve the remaining sequence. With multiple
            # families, replan as each newly observed transition becomes known.
            self.plan = self.solve(jobs, now, prev)
            first = self.plan.pop()
        self.done += 1
        self.work += next(j[0] for j in jobs if j[-1] == first)
        return first

    def forecast(self, jobs, now, prev, missing):
        # All first actions face identical draws of future jobs and setups.
        multi = self.multiple
        families = 3 if multi else 1
        weights = (1, 1, 2, 3, 5) if multi else (1, 1, 2, 3, 5, 8)
        if self.draws == 0:

            def priority(job):
                p, d, w, f, _, _ = job
                delay = self.known.get((prev, f), 0)
                return w / (p + delay) * exp(-max(0, d - p - delay - now) / 30.0 - delay / 10.0)

            return max(jobs, key=priority)[-1]
        scores = [0.0] * len(jobs)
        for rep in range(self.draws):
            durations = [4 + self.draw(21) for _ in range(missing)]
            work = self.work + sum(j[0] for j in jobs) + sum(durations)
            window = max(1, int((0.4 if multi else 0.5) * work) - now)
            setup = [
                [0 if i == j else self.known.get((i, j), 3 + self.draw(9)) for j in range(families)]
                for i in range(families)
            ]
            setup.append([0] * families)
            stream = jobs[:]
            for p in durations:
                r = now + 1 + self.draw(window)
                d = r + p + int(work * (0.15 if multi else 0.1)) + self.draw(int(0.45 * work) + 1)
                stream.append((p, d, weights[self.draw(len(weights))], self.draw(families), r, -1))
            for i in range(len(jobs)):
                todo = stream[:]
                k = i
                t = now
                f = prev
                while todo:
                    p, d, w, g, r, _ = todo.pop(k)
                    t += setup[f][g] + p
                    f = g
                    scores[i] += w * max(0, t - d)
                    if not todo:
                        break
                    t = max(t, min(j[4] for j in todo))
                    highest = -1.0
                    for a, (p, d, w, g, r, _) in enumerate(todo):
                        if r > t:
                            continue
                        delay = setup[f][g]
                        priority = (
                            w / (p + delay) * exp(-max(0, d - p - delay - t) / 30.0 - delay / 10.0)
                        )
                        if priority > highest:
                            highest = priority
                            k = a
        return jobs[scores.index(min(scores))][-1]

    def solve(self, jobs, now, prev):
        # Dominance within a family. Swapping a longer, less urgent,
        # lower-weight job with its predecessor cannot increase tardiness.
        deps = []
        for i, (p, d, w, f, _, _) in enumerate(jobs):
            deps.append(
                sum(
                    1 << j
                    for j, (q, e, v, g, _, _) in enumerate(jobs)
                    if f == g and q <= p and e <= d and v >= w and (q, e, -v, j) < (p, d, -w, i)
                )
            )
        # Pareto states per completed set and last family. Unseen switches
        # have a uniform 3..11 prior, approximated here by their mean.
        layer = {(0, prev): [(now, 0, [])]}
        for _ in jobs:
            nxt = {}
            for (mask, last), states in layer.items():
                for i, (p, d, w, f, _, idx) in enumerate(jobs):
                    bit = 1 << i
                    if mask & bit or deps[i] & ~mask:
                        continue
                    key = (mask | bit, f)
                    frontier = nxt.setdefault(key, [])
                    length = p + (0 if last in (-1, f) else self.known.get((last, f), 7))
                    for time, cost, path in states:
                        t = time + length
                        c = cost + w * max(0, t - d)
                        if any(a <= t and b <= c for a, b, _ in frontier):
                            continue
                        frontier[:] = [(a, b, s) for a, b, s in frontier if a < t or b < c]
                        frontier.append((t, c, [idx] + path))
            # Bound work on large incomparable sets in the setup regime.
            if self.multiple and len(nxt) > 1500:

                def bound(key):
                    mask, _ = key
                    t, c, _ = min(nxt[key])
                    return c + sum(
                        w * max(0, t + p - d)
                        for i, (p, d, w, _, _, _) in enumerate(jobs)
                        if not mask & (1 << i)
                    )

                nxt = {key: nxt[key] for key in sorted(nxt, key=bound)[:1500]}
            layer = nxt
        return min((c, t, s) for states in layer.values() for t, c, s in states)[-1]
