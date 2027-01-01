// Copyright 2026 Garena Online Private Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Modified for this study: scalar C++ port of the Walker2d action equations
// from envpool/mujoco/gym/heuristic.py (v1.4.0). The state adapter below is an
// earlier development model. The final evaluation uses only the Python
// controller.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
using std::clamp;
inline void gait(double *o, int t, double *u) {
  double z = o[0], pitch = o[1], vz = o[9], spin = o[10], height = z - 1.13,
         lean = pitch + .04 * spin, slow = 7 - o[8];
  double reach[2], load[2], adv[2];
  double hip[] = {o[2], o[5]}, knee[] = {o[3], o[6]}, ankle[] = {o[4], o[7]},
         dh[] = {o[11], o[14]}, dk[] = {o[12], o[15]}, da[] = {o[13], o[16]};
  for (int a = 0; a < 2; a++) {
    double thigh = hip[a] - pitch, shin = thigh + knee[a];
    reach[a] = .45 * sin(thigh) + .50 * sin(shin);
    double heel = z - .2 * cos(pitch) - .45 * cos(thigh) - .5 * cos(shin);
    double gap = heel + .2 * std::min(0., sin(shin + ankle[a])) - .06;
    load[a] = clamp(1. - 8 * gap, 0., 1.);
    adv[a] = hip[a] + .0375 * dh[a];
  }
  double lead = tanh(3 * (reach[0] - reach[1])),
         swing = tanh(2 * (adv[0] - adv[1])), start = std::max(0., 1 - t / 25.);
  for (int a = 0; a < 2; a++) {
    int b = 1 - a;
    double drive = -2.989 * hip[a] - 1.903 * knee[a] - .103 * dk[a] +
                   1.858 * knee[b] + .08134 * dk[b] - .02659 * da[b] -
                   3.375 * reach[b] -
                   (.9855 + 1.798 * pitch - .094 * slow + .1444 * spin);
    drive += load[a] * (1.104 + .1501 * dk[a] - 1.854 * lean + 1.015 * vz) +
             load[b] * (1.782 * lean - .2242 * slow);
    drive += lead * (2.946 * lean - 2.43 * height - .1287 * vz +
                     1.06 * knee[a] + 1.73 * ankle[a]) +
             swing * (.7989 + .9646 * knee[a] - 1.047 * ankle[a]);
    double bend = 1.277 * hip[a] - 1.896 * knee[a] + 1.035 * ankle[a] -
                  .2236 * dk[a] - .03687 * da[a] - .7231 * knee[b] -
                  .3914 * ankle[b] + .2525 * dh[b] -
                  (4.462 * pitch - .2117 * slow + .2027 * vz + .1621 * spin) -
                  1.74 * start;
    bend -= load[a] * (.7559 + 1.422 * (hip[a] - pitch) - .3005 * ankle[a] -
                       13.52 * height - 1.124 * lean - .8521 * vz) +
            load[b] * (1.025 - 1.399 * lean);
    bend += lead * (1.698 * lean - 13.34 * height - 1.216 * vz - .4182 * slow +
                    .9865 * knee[a] + 1.061 * ankle[a]) -
            swing * (.6197 + .3054 * ankle[a]);
    double toe = .6828 * knee[a] + .06861 * dk[a] - .07498 * da[a] +
                 .1718 * hip[b] + 1.827 * knee[b] - .01278 * dk[b] +
                 .09559 * spin + .9042 * start;
    toe -= load[a] * (.2436 - 1.289 * ankle[a] - 6.285 * height + 2.014 * lean -
                      .6747 * vz - .3592 * slow) +
           .1721 * slow * load[b];
    toe -= lead * (1.104 - 1.02 * lean + 1.793 * height + .2928 * vz +
                   .6044 * knee[a] - 2.788 * ankle[a]);
    toe += swing * (.8552 - 1.055 * knee[a] - 1.956 * ankle[a]);
    u[3 * a] = tanh(drive);
    u[3 * a + 1] = tanh(bend);
    u[3 * a + 2] = tanh(toe);
    lead = -lead;
    swing = -swing;
    start = -start;
  }
}
#include "ankle.h"
struct Player {
  Foot feet[2];
  bool exact = true;
  double last[17], est[8], u[6] = {}, du[6] = {}, lag = .2, var = 0, offset = 0;
  bool active = false;
  void act(double *o, int t, double *a, const double *p) {
    bool miss =
        feet[0].mismatch(t, o, 2, u[2]) | feet[1].mismatch(t, o, 5, u[5]);
    double x[17];
    memcpy(x, o, sizeof x);
    if (!t) {
      double peak = 0;
      for (int i = 2; i < 17; i++)
        peak = std::max(peak, fabs(o[i]));
      active = peak > .0051 || fabs(o[1]) > .0051 || fabs(o[0] - 1.25) > .0051;
      exact = !active;
      if (active) {
        x[0] = 1.25;
        for (int i = 1; i < 8; i++)
          x[i] = 0;
        if (peak < .04)
          offset = o[1];
      }
    } else {
      double d2 = 0, u2 = 0, dp = 0, maxv = 0;
      for (int i = 0; i < 6; i++) {
        double dv = o[11 + i] - last[11 + i];
        d2 += dv * dv;
        u2 += du[i] * du[i];
        dp += dv * du[i];
        maxv = std::max(maxv, fabs(o[11 + i]));
      }
      if (t == 1 && maxv < 1.)
        lag = 1;
      if (t > 1)
        lag = .975 * lag +
              .025 * clamp((.21 - dp / (.01 + sqrt(d2 * u2))) / .45, -.5, 1.5);
      if (maxv > 10.0001 ||
          fabs(o[0] - last[0] - .004 * (o[9] + last[9])) > .01)
        exact = false;
      if (!exact || miss || lag > .50)
        active = true;
      if (active && !exact) {
        double res = 0;
        int n = 0;
        for (int i = 0; i < 8; i++) {
          double r = o[i] - last[i] - .004 * (o[9 + i] + last[9 + i]);
          if (std::max(fabs(o[9 + i]), fabs(last[9 + i])) < 9.6) {
            res += r * r;
            n++;
          }
        }
        var = .85 * var + .15 * std::min(.09, res / (2 * std::max(1, n)));
        double w = clamp((var - .00025) / .0006, 0., 1.);
        for (int i = 0; i < 8; i++) {
          double pred = est[i] + .004 * (o[9 + i] + last[9 + i]),
                 r = o[i] - pred;
          if (i == 0)
            x[i] = pred + (.0001 + .018 * w) * r;
          else {
            bool clip = std::max(fabs(o[9 + i]), fabs(last[9 + i])) > 9.6;
            double g = clip ? 1. : (i == 1 ? .28 : .55);
            x[i] = o[i] - w * (1. - g) * r;
          }
        }
      }
    }
    memcpy(last, o, sizeof last);
    memcpy(est, x, sizeof est);
    if (active) {
      double f = t ? p[0] : 0;
      double lead[] = {p[1], p[2], p[3], p[4], p[5], p[3], p[4], p[5]};
      double vel[] = {p[6], p[7], p[8], p[9], p[10], p[8], p[9], p[10]};
      for (int i = 0; i < 8; i++) {
        x[i] += .008 * (f + lead[i]) * o[i + 9];
        x[i + 9] *= vel[i];
      }
      x[1] -= offset;
      for (int i = 0; i < 2; i++) {
        x[2 + i * 3] += p[14];
        x[3 + i * 3] += p[15];
        x[4 + i * 3] += p[16];
      }
      x[0] += p[11];
      x[1] += p[12];
      x[8] += p[13];
    }
    gait(x, t, a);
    if (active)
      for (int i = 0; i < 6; i++) {
        a[i] = clamp(a[i] * p[17 + i % 3] + p[20 + i % 3] * u[i], -1., 1.);
      }
    for (int i = 0; i < 6; i++) {
      du[i] = a[i] - u[i];
      u[i] = a[i];
    }
  }
};
