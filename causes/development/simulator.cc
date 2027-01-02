// Offline noisy-observation surrogate. Reuse the public gait and old simulator.
#define Player Previous
#include "../../direct/development/controller.h"
#undef Player

// Assume unit mass here. Approximate an online pitch offset detector.
struct Player {
  double u[6]{}, prev[17]{}, est[8]{}, variance[8]{}, var = 0., pitch = 0.;
  double offset = 0, integrated = 0, last_error = 0;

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
      if (peak < .038) offset = o[1];
      last_error = o[1];
    } else {
      if (fabs(o[10]) < 9.6 && fabs(prev[10]) < 9.6) {
        integrated += .004 * (o[10] + prev[10]);
        double change = o[1] - integrated - last_error;
        if (t <= 8 && var < .0004)
          offset += .28*(o[1]-integrated-offset);
        else if (fabs(change) > .024 + 3.3*sqrt(var) && fabs(change) < .13 && var < .00025)
          offset = clamp(offset+change, -.09, .09);
      }
      last_error = o[1] - integrated;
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
    // Independent correction for forward pitch and a low, descending torso.
    double roll = clamp((x[1] + .035*x[10] - .42)*3., 0., 1.);
    double low = clamp((1.00-x[0]-.018*x[9])*8.,0.,1.);
    x[1] += p[26]*roll+p[27]*low;
    x[0] += p[28]*roll+p[29]*low;
    x[8] += p[30]*roll+p[31]*low;
    gait(x, t, a);
    double m = 1;
    for (int i = 0; i < 6; i++)
      u[i] = a[i] =
          clamp(m * (p[17 + i % 3] * a[i] + p[20 + i % 3] * u[i]), -1., 1.);
  }
};
#include "../../direct/development/simulator.cc"
