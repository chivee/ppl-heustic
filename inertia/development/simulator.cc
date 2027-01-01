// Offline noisy-observation surrogate. Reuse the public gait and old simulator.
#define Player Previous
#include "../../direct/development/controller.h"
#undef Player

// An approximate, continuous mass estimate for gain development. Only use
// qualified hip impulses. The final actor integrates a discrete posterior.
struct Player {
  double u[6]{}, prev[17]{}, est[8]{}, variance[8]{}, var = 0., pitch = 0.;
  double precision = 64, moment = 64, scale = 1, offset = 0;

  void update_mass(const double *b, int t) {
    const auto a = prev;
    double turn = .004 * (a[10] + b[10]), theta = pitch + .5 * turn;
    pitch += turn;
    for (int k : {2, 5})
      if (t > 1 && std::max(a[k], b[k]) > -.04)
        return;
    for (int k : {8, 9, 10, 11, 14})
      if (std::max(fabs(a[k]), fabs(b[k])) > 9.65)
        return;
    double x = .069246 * (b[10] - a[10]) +
               .733038 * (cos(theta) * (b[8] - a[8]) -
                          sin(theta) * (b[9] - a[9] + .07848));
    double va = a[11] + a[14], vb = b[11] + b[14];
    double y = .8 * (u[0] + u[3]) - .01 * (vb - va) - .0004 * (va + vb);
    if (fabs(x) < .13 || fabs(y - x) > .28 * fabs(x))
      return;
    double w = 1. / (.00015 + 1.5 * var);
    if (t == 1)
      w = 300;
    if (precision > 300 && fabs(y - x * scale) > .05 + 3 * sqrt(var))
      return;
    precision += w * x * x;
    moment += w * x * y;
    scale = clamp(moment / precision, .8, 1.2);
  }

  void act(double *o, int t, double *a, const double *p) {
    double x[17];
    memcpy(x, o, sizeof x);
    if (!t) {
      x[0] = 1.25;
      for (int k = 1; k < 8; k++)
        x[k] = 0;
      double peak = 0;
      for (int k = 2; k < 17; k++)
        peak = std::max(peak, fabs(o[k]));
      if (peak < .04)
        offset = o[1];
    } else {
      update_mass(o, t);
      double sum = 0, delta[8]{};
      int n = 0;
      for (int i = 0; i < 8; i++) {
        int j = i + 9;
        delta[i] = .004 * (prev[j] + o[j]);
        if (std::max(fabs(o[j]), fabs(prev[j])) < 9.6) {
          double r = o[i] - prev[i] - delta[i];
          sum += r * r;
          n++;
        }
      }
      var = .85 * var + .15 * std::min(.09, sum / (2 * std::max(1, n)));
      double w = clamp((var - .00025) / .0006, 0., 1.);
      double caps[] = {0, .034, .065, .09, .13, .065, .09, .13};
      for (int i = 0; i < 8; i++) {
        int j = i + 9;
        double pred = est[i] + delta[i];
        if (!i) {
          x[i] = pred + (.0001 + .018 * w * exp(p[23])) * (o[i] - pred);
          continue;
        }
        int sat = (fabs(o[j]) >= 9.6) + (fabs(prev[j]) >= 9.6);
        double extra = caps[i] * (sat == 2 ? 1 : sat ? .16 : 0) * exp(p[24]);
        pred += o[j] + prev[j] > 0 ? extra : -extra;
        double pv = variance[i] + (sat == 2 ? .64 * caps[i] * caps[i]
                                   : sat    ? .00027
                                            : .000016) *
                                      exp(p[25]);
        double gain = pv / (pv + std::max(var, .03 * sum));
        variance[i] = pv * (1 - gain);
        x[i] = pred + gain * (o[i] - pred);
      }
    }
    memcpy(est, x, sizeof est);
    memcpy(prev, o, sizeof prev);
    for (int i = 0; i < 8; i++) {
      int j = i < 5 ? i : i - 3;
      x[i] += .008 * (p[0] + p[j + 1]) * o[i + 9];
      x[i + 9] *= p[j + 6];
      x[i] += p[j < 2 ? 11 + j : 12 + j];
    }
    x[1] -= offset;
    x[8] += p[13];
    gait(x, t, a);
    double m = fabs(scale - 1.) > .02 ? pow(scale, .82) : 1;
    for (int i = 0; i < 6; i++)
      u[i] = a[i] =
          clamp(m * (p[17 + i % 3] * a[i] + p[20 + i % 3] * u[i]), -1., 1.);
  }
};
#include "../../direct/development/simulator.cc"
