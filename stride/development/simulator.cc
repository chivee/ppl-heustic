#include "../../direct/development/controller.h"
#include "tracker.h"
#include <mujoco/mujoco.h>
mjModel *base;
extern "C" int init(const char *p) {
  char err[1024];
  base = mj_loadXML(p, NULL, err, sizeof err);
  return base && base->nq == 9 && base->nv == 9 && base->nu == 6;
}
struct Context {
  mjModel *m;
  mjData *d;
  Context() {
    m = mj_copyModel(NULL, base);
    d = mj_makeData(m);
  }
  ~Context() {
    mj_deleteData(d);
    mj_deleteModel(m);
  }
};
extern "C" void run(int n, int width, const double *params, const double **data,
                    double *res, int nt, int lim) {
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
  for (int j = 0; j < n; j++) {
    thread_local Context ctx;
    auto m = ctx.m;
    auto d = ctx.d;
    auto q = data[j];
    auto p = params + j * width;
    for (int k = 0; k < m->ngeom * 3; k++)
      m->geom_friction[k] = q[0] * base->geom_friction[k];
    for (int k = 1; k < m->nbody; k++)
      m->body_mass[k] = q[1] * base->body_mass[k];
    for (int k = 3; k < m->nbody * 3; k++)
      m->body_inertia[k] = q[1] * base->body_inertia[k];
    mj_setConst(m, d);
    mj_resetData(m, d);
    memcpy(d->qpos, q + 2, 9 * 8);
    memcpy(d->qvel, q + 11, 9 * 8);
    mj_forward(m, d);
    Track agent(q);
    double score = 0;
    int len = 0;
    for (int i = 0; i < 310; i++) {
      double x[17], a[6], prior[6];
      memcpy(prior, agent.u, sizeof prior);
      auto tape = q + 59 + 18 * i;
      for (int k = 0; k < 8; k++)
        x[k] = d->qpos[k + 1] + tape[k];
      for (int k = 0; k < 9; k++)
        x[8 + k] = clamp(d->qvel[k], -10., 10.) + tape[8 + k];
      agent.act(x, i, a, p);
      double pen = 0;
      for (int k = 0; k < 6; k++) {
        double u = tape[17] ? prior[k] : a[k];
        d->ctrl[k] = u;
        pen += u * u;
      }
      double before = d->qpos[0];
      for (int k = 0; k < 4; k++)
        mj_step(m, d);
      bool ok = d->qpos[1] > .8 && d->qpos[1] < 2 && fabs(d->qpos[2]) < 1;
      score += (d->qpos[0] - before) / .008 + (ok ? 1 : 0) - .001 * pen;
      len++;
      if (!ok)
        break;
    }
    res[2 * j] = score;
    res[2 * j + 1] = len;
  }
}
