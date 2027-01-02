// Approximate rollout for development. The final agent is stride/policy.py.
struct Track {
  double z, gv, bias, scale, u[6], prev[17]{}, phase = -1, last = 0;
  int time;
  Track(const double *q) {
    z = q[31];
    gv = q[34];
    bias = clamp(q[52] - q[32], -.09, .09);
    scale = q[36];
    time = q[22];
    memcpy(u, q + 23, sizeof u);
  }
  void act(const double *o, int t, double *act, const double *p) {
    auto r = p + 24;
    auto K = r + 69 * 32;
    double x[17];
    memcpy(x, o, sizeof x);
    if (t)
      z += .004 * (o[9] + gv);
    gv = o[9];
    x[0] = z;
    x[1] -= bias;
    double target = phase + 1.;
    int steps = t ? 4 : 35;
    int ix = int(floor(target + .5));
    double num = 0, den = 0;
    for (int i = ix - steps; i <= ix + steps; i++) {
      int j = (i + 69) % 69;
      auto a = r + j * 32;
      double err = t ? p[4] * (i - target) * (i - target) : 0.;
      for (int k = 1; k < 17; k++) {
        double delta = x[k] - a[k];
        double w = k == 1 ? .65 : k < 8 ? 1. : p[3] * (k == 8 ? .04 : .0023);
        err += delta * delta * w;
      }
      double prob = exp(-err / p[2]);
      num += prob * i;
      den += prob;
    }
    phase = (num / (den + 1.e-80));
    if (phase < 0)
      phase += 69;
    if (phase >= 69)
      phase -= 69;
    double delay = p[1];
    double f = phase;
    int j = int(f);
    double w = f - j;
    auto a = r + j * 32;
    auto b = r + ((j + 1) % 69) * 32;
    int jprev = int(last);
    double frac = last - jprev;
    auto c = r + jprev * 32;
    auto d = r + ((jprev + 1) % 69) * 32;
    double diff[17];
    for (int k = 0; k < 17; k++) {
      double val = x[k] - ((1. - w) * a[k] + w * b[k]);
      if (t && k >= 10 && fabs(o[k]) > 9.5) {
        double predicted = (1. - frac) * c[k - 9] + frac * d[k - 9];
        double now = (1. - w) * a[k - 9] + w * b[k - 9];
        double dv = (o[k - 9] - prev[k - 9] - (now - predicted)) / .008;
        val = p[5] * clamp(dv, -12., 12.) + (1. - p[5]) * val;
      }
      diff[k] = val;
    }
    double outphase = phase + delay;
    if (outphase < 0)
      outphase += 69;
    if (outphase >= 69)
      outphase -= 69;
    int m = int(outphase);
    double frac2 = outphase - m;
    auto aa = r + m * 32;
    auto bb = r + ((m + 1) % 69) * 32;
    double gain = pow(scale, p[6]);
    double base[6];
    for (int k = 0; k < 8; k++) {
      int j = k > 4 ? k - 3 : k;
      x[k] += p[9] * .008 * x[k + 9] + p[j + 15];
      x[k + 9] *= p[j + 10];
    }
    x[8] += p[23];
    gait(x, time + t, base);
    double dyn = pow(scale, p[20]);
    for (int k = 0; k < 6; k++)
      base[k] = dyn * (base[k] * p[21] + u[k] * p[22]);
    double blend = p[7];
    for (int k = 0; k < 6; k++) {
      double df = 0;
      for (int l = 0; l < 17; l++) {
        double v = K[(6 * j + k) * 17 + l] * (1. - w) +
                   K[(6 * ((j + 1) % 69) + k) * 17 + l] * w;
        df += v * diff[l];
      }
      double v0 = aa[17 + k] * (1. - frac2) + bb[17 + k] * frac2;
      double cmd = gain * (p[8] * v0 + p[0] * df);
      act[k] = u[k] =
          clamp((1. - blend) * clamp(cmd, -1., 1.) + blend * base[k], -1., 1.);
    }
    memcpy(prev, o, sizeof prev);
    last = phase;
  }
};
