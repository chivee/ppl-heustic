"""Sanity check: the exact Exp 1 observation noise branch on its ten default seeds."""
import csv
import sys

from hl_audit.perturbations import wrap_env
from walker import Policy, make_env, run_episode

if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(('seed','noise','return','steps'))
    for s in range(10):
        for noise in (0., .05):
            env = wrap_env(make_env('Walker2d-v5'), 'obs_noise_std', value=noise, rng_seed=s)
            try:
                ep = run_episode(env, Policy('raw'), seed=s, max_steps=1000)
                out.writerow((s, noise, ep.return_, ep.length))
            finally:
                env.close()
