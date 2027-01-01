"""Static feedback parameters. Positions and velocities follow Walker observation order."""
import numpy as np


def feedback(lead, gain, bias, speed, output, previous):
    # Mirror left-leg settings for the right leg.
    expand = lambda row: np.array([*row, *row[2:]])
    return (expand(lead), expand(gain), np.r_[expand(bias), speed],
            np.tile(output, 2), np.tile(previous, 2))


DELAY = feedback(
    [0.44728, 0.3359, -0.01005, 0.75025, 1.12944],
    [0.92838, 1.02391, 0.64475, 0.77565, 0.93581],
    [0.00451, 0.01929, 0.00578, 0.00242, -0.02317],
    -0.00036,
    [0.94084, 1.10578, 0.97631],
    [0.02772, -0.0491, 0.00279],
)

NOISY = feedback(
    [-0.11719, 0.75, 1.35471, 0.07681, 1.26158],
    [0.93609, 0.92615, 0.74887, 0.84338, 0.80719],
    [0.01028, 0.01322, 0.06395, 0.00462, -0.03118],
    0.06554,
    [0.94771, 0.94513, 1.01343],
    [0.03755, 0.07207, 0.01609],
)
