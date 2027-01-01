struct Foot {
  double px[2]{}, pz[2]{}, theta[2]{}, ankle[2]{}, cmd[2]{}, speed = 0;
  int valid = 0;
  bool mismatch(int t, const double *o, int k, double u) {
    double hip = o[k] - o[1], shin = hip + o[k + 1], joint = o[k + 2],
           angle = joint + shin;
    double x = -.2 * sin(o[1]) + .45 * sin(hip) + .50 * sin(shin);
    double z = o[0] - .2 * cos(o[1]) - .45 * cos(hip) - .50 * cos(shin);
    double gap = z + .2 * std::min(0., sin(angle)) - .06;
    valid =
        gap > .005 && fabs(joint) < .775 && fabs(o[8]) < 9.99 ? valid + 1 : 0;
    double dx = x - 2 * px[1] + px[0] + .004 * (o[8] - speed);
    double dz = z - 2 * pz[1] + pz[0] + .008 * .008 * 9.81;
    double target = (.055665 * (angle - 2 * theta[1] + theta[0]) +
                     .01 * (joint - 2 * ankle[1] + ankle[0]) +
                     .31667 * (dz * cos(theta[1]) - dx * sin(theta[1])) +
                     .0004 * (joint - ankle[0])) /
                    .0064;
    bool ans = valid >= 3 && fabs(target - .5 * (u + cmd[1])) > .115;
    speed = cmd[0];
    cmd[0] = o[8];
    cmd[1] = u;
    px[0] = px[1];
    px[1] = x;
    pz[0] = pz[1];
    pz[1] = z;
    theta[0] = theta[1];
    theta[1] = angle;
    ankle[0] = ankle[1];
    ankle[1] = joint;
    return ans;
  }
};
