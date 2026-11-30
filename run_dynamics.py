"""Intermediate closed-loop test: the planner drives a vehicle with dynamics.

A layer between the kinematic benchmark (run_benchmark.py, the pursuer is a
point that moves exactly as planned) and the Gazebo flights (ros2_sim). The
loop has the structure of ros2_sim/ros2_sim/alpha_guard_controller.py:

  planner, 5 Hz   a virtual pursuer moves on the roadmap with the chosen
                  strategy; it HOLDS while the vehicle lags by more than
                  hold_dist
  control, 30 Hz  the vehicle tracks the virtual pursuer with a PD law on the
                  position error and its own velocity
  vehicle         'hexacopter': planar point mass, first-order velocity loop,
                                speed and acceleration limits; it flies above
                                the walls and tracks the virtual pursuer directly
                  'unicycle'  : heading state, forward speed and turn rate
                                with speed and acceleration limits; a ground
                                vehicle, it follows the path of the virtual pursuer
                  'kinematic' : the vehicle is the virtual pursuer (no lag)

Lengths are in meters (scale m per polygon unit), as in the Gazebo world.
The metrics are those of ros2_sim/scripts/analyze_trials.py: acceleration RMS,
commanded direction reversals per minute, lag, held fraction, and %LOS of the
vehicle and of the virtual pursuer.

    python run_dynamics.py --polygon poly9 --models hexacopter unicycle --seeds 20
"""
import argparse
import collections
import contextlib
import math
import multiprocessing
import os
import random
import statistics as st
import time
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
T_SETTLE = 15.0           # s, discarded at the start of a trial (as in analyze_trials.py)
REV_FLOOR = 0.15          # m/s, commands below this speed are ignored for reversals


@dataclass
class Params:
    scale: float = 0.05           # m per polygon unit (Gazebo world of poly9)
    plan_dt: float = 0.2          # s  (5 Hz planner)
    ctrl_dt: float = 1.0 / 30.0   # s  (30 Hz control and integration)
    v_p: float = 0.8              # m/s, virtual pursuer
    v_e: float = 1.0              # m/s, evader
    hold_dist: float = 2.0        # m
    kp: float = 1.0
    kd: float = 0.8
    v_max: float = 1.5            # m/s, vehicle speed limit
    a_max: float = 2.5            # m/s^2, vehicle acceleration limit
    tau: float = 0.4              # s, time constant of the hexacopter velocity loop
    w_max: float = 2.0            # rad/s, unicycle turn rate limit
    aw_max: float = 6.0           # rad/s^2, unicycle angular acceleration limit
    k_theta: float = 3.0          # unicycle heading gain
    vel_gain: float = 1.0         # fraction of the commanded velocity that the hexacopter reaches
    tau_att: float = 0.0          # s, lag with which the hexacopter's acceleration follows the demand (attitude loop)
    pop_radius: float = 0.15      # m, a trail point is dropped when the vehicle is this close to it
    budget_cap: float = 0.5       # s, the planner advances the virtual pursuer by at most v_p * budget_cap per tick


class Hexacopter:
    """Planar point mass. The commanded velocity is reached through a
    first-order loop whose acceleration is clipped at a_max."""
    def __init__(self, pos, P):
        self.x, self.y = pos
        self.vx = self.vy = 0.0
        self.ax = self.ay = 0.0
        self.P = P
        self.sat = 0

    def step(self, carrot, dt):
        P = self.P
        cx = P.kp * (carrot[0] - self.x) - P.kd * self.vx
        cy = P.kp * (carrot[1] - self.y) - P.kd * self.vy
        n = math.hypot(cx, cy)
        if n > P.v_max:
            cx, cy = cx * P.v_max / n, cy * P.v_max / n
        ax, ay = (P.vel_gain * cx - self.vx) / P.tau, (P.vel_gain * cy - self.vy) / P.tau
        a = math.hypot(ax, ay)
        if a > P.a_max:
            ax, ay = ax * P.a_max / a, ay * P.a_max / a
            self.sat += 1
        if P.tau_att > 0:                        # the thrust direction lags the demand
            k = min(1.0, dt / P.tau_att)
            self.ax += k * (ax - self.ax)
            self.ay += k * (ay - self.ay)
            ax, ay = self.ax, self.ay
        self.vx += ax * dt
        self.vy += ay * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        return cx, cy


class Unicycle:
    """Heading theta, forward speed v, turn rate w. It drives toward the
    carrot: it turns to face it and moves forward in proportion to the
    component of the desired velocity along its heading."""
    def __init__(self, pos, P):
        self.x, self.y = pos
        self.th = None
        self.v = self.w = 0.0
        self.P = P
        self.sat = 0

    def step(self, carrot, dt):
        P = self.P
        vx, vy = self.v * math.cos(self.th or 0.0), self.v * math.sin(self.th or 0.0)
        cx = P.kp * (carrot[0] - self.x) - P.kd * vx
        cy = P.kp * (carrot[1] - self.y) - P.kd * vy
        n = math.hypot(cx, cy)
        if n > P.v_max:
            cx, cy = cx * P.v_max / n, cy * P.v_max / n
            n = P.v_max
        if self.th is None:                      # start facing the first command
            self.th = math.atan2(cy, cx) if n > 1e-9 else 0.0
        err = math.atan2(cy, cx) - self.th if n > 1e-6 else 0.0
        err = (err + math.pi) % (2 * math.pi) - math.pi
        v_des = n * max(0.0, math.cos(err))
        w_des = max(-P.w_max, min(P.w_max, P.k_theta * err))
        dv = max(-P.a_max * dt, min(P.a_max * dt, v_des - self.v))
        dw = max(-P.aw_max * dt, min(P.aw_max * dt, w_des - self.w))
        if abs(v_des - self.v) > P.a_max * dt:
            self.sat += 1
        self.v += dv
        self.w += dw
        self.th += self.w * dt
        self.x += self.v * math.cos(self.th) * dt
        self.y += self.v * math.sin(self.th) * dt
        return cx, cy


class NaivePursuer:
    """Min-Max goal without the stable-node controller: a fresh shortest path
    at every planner tick, followed as returned (the comparison of the
    Gazebo study)."""
    def __init__(self, data, evader_start, speed):
        from benchmark.pursuers import MinMaxAlphaPursuer
        self._mm = MinMaxAlphaPursuer(data, evader_start, speed)
        self.data, self.speed = data, speed
        self.pos = list(self._mm.pos)

    def step(self, evader_pos, path_lengths):
        from shapely.geometry import Point
        from graph import dijkstra
        target = self._mm.target(evader_pos, path_lengths)
        _, wp = dijkstra(self.data.graph, tuple(self.pos), Point(*target))
        pos, rem = list(self.pos), self.speed
        for node in list(wp[1:]) + [target]:
            dx, dy = node[0] - pos[0], node[1] - pos[1]
            d = math.hypot(dx, dy)
            if d < 1e-9:
                continue
            if d <= rem:
                pos, rem = [node[0], node[1]], rem - d
            else:
                pos = [pos[0] + dx / d * rem, pos[1] + dy / d * rem]
                break
        self.pos = pos
        return tuple(pos)


def _make_pursuer(strategy, data, ev_start, speed):
    if strategy == 'naive-dijkstra':
        return NaivePursuer(data, ev_start, speed)
    from benchmark.pursuers import PURSUER_CLASSES
    return PURSUER_CLASSES[strategy](data, ev_start, speed)


def run_trial(data, model, strategy, seed, duration, P, trail_models=('unicycle',)):
    from skeleton import seed_evader_rng
    from geometry import get_random_point_in_polygon
    from ker_pipeline import compute_path_lengths
    from benchmark.evaders import SkeletonEvader
    from benchmark.metrics import alphas_at, has_los
    from shapely.geometry import Point
    from shapely.prepared import prep

    random.seed(seed)
    seed_evader_rng(seed)
    s = P.scale
    start = get_random_point_in_polygon(data.shapely_env)
    evader = SkeletonEvader(data.skel_nodes, data.skel_adj, data.shapely_env,
                            (start.x, start.y), P.v_e * P.plan_dt / s)
    pursuer = _make_pursuer(strategy, data, (start.x, start.y), P.v_p * min(P.plan_dt, P.budget_cap) / s)
    virt = tuple(pursuer.pos)
    veh = {'hexacopter': Hexacopter, 'unicycle': Unicycle}.get(model)
    veh = veh((virt[0] * s, virt[1] * s), P) if veh else None
    room = prep(data.shapely_env.buffer(1.0))
    env_poly = data.shapely_env
    use_trail = veh is not None and model in trail_models
    trail = collections.deque()
    exc = 0.0

    sub = max(1, round(P.plan_dt / P.ctrl_dt))
    dt = P.plan_dt / sub
    ts, xs, ys, cmds = [], [], [], []
    los_v = los_p = held_n = ticks = outside = 0
    lag_sum = alpha_sum = virt_path = 0.0
    t = 0.0
    for _ in range(int(round(duration / P.plan_dt))):
        ex, ey = evader.pos
        pl = compute_path_lengths(ex, ey, data)
        vpos = (veh.x, veh.y) if veh else (virt[0] * s, virt[1] * s)
        if use_trail and trail:                  # backlog along the path that the virtual pursuer took
            pts = [vpos] + list(trail)
            lag = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
        else:
            lag = math.hypot(vpos[0] - virt[0] * s, vpos[1] - virt[1] * s)
        held = lag > P.hold_dist
        if not held:
            pursuer.step((ex, ey), pl)
            moved = math.hypot(pursuer.pos[0] - virt[0], pursuer.pos[1] - virt[1]) * s
            if t > T_SETTLE:
                virt_path += moved
            virt = tuple(pursuer.pos)
            if use_trail and moved > 1e-6:
                trail.append((virt[0] * s, virt[1] * s))
        alphas = alphas_at(virt, pl, data)
        if t > T_SETTLE:
            ticks += 1
            held_n += held
            lag_sum += lag
            los_p += has_los(virt, (ex, ey), data)
            los_v += has_los((vpos[0] / s, vpos[1] / s), (ex, ey), data)
            q = Point(vpos[0] / s, vpos[1] / s)
            if not room.covers(q):
                outside += 1
                exc = max(exc, env_poly.distance(q) * s)
            fin = [a for a in alphas.values() if math.isfinite(a)]
            alpha_sum += max(fin) if fin else 0.0
        carrot = (virt[0] * s, virt[1] * s)
        for _ in range(sub):
            if veh:
                if use_trail:                    # follow the path, do not cut toward the virtual pursuer
                    while len(trail) >= 2 and (
                            math.dist(trail[1], (veh.x, veh.y)) <= math.dist(trail[0], (veh.x, veh.y))
                            or math.dist(trail[0], (veh.x, veh.y)) < P.pop_radius):
                        trail.popleft()
                    if len(trail) == 1 and math.dist(trail[0], (veh.x, veh.y)) < 0.05:
                        trail.popleft()
                    if trail:
                        # steer toward the next path point, with the speed that the
                        # backlog along the path calls for
                        pts = [(veh.x, veh.y)] + list(trail)
                        back = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
                        d0 = math.dist(trail[0], (veh.x, veh.y))
                        if d0 > 1e-6:
                            carrot = (veh.x + (trail[0][0] - veh.x) / d0 * back,
                                      veh.y + (trail[0][1] - veh.y) / d0 * back)
                        else:
                            carrot = trail[0]
                    else:
                        carrot = (virt[0] * s, virt[1] * s)
                c = veh.step(carrot, dt)
                px, py = veh.x, veh.y
            else:
                c = ((carrot[0] - vpos[0]) / P.plan_dt, (carrot[1] - vpos[1]) / P.plan_dt)
                px, py = carrot
            t += dt
            if t > T_SETTLE:
                ts.append(t); xs.append(px); ys.append(py); cmds.append(c)
        evader.step(dt=1.0, pursuer_alphas=alphas, pursuer_pos=virt)

    # acceleration from positions on a 0.1 s grid, reversals from the commands
    k = max(1, round(0.1 / dt))
    gx, gy = xs[::k], ys[::k]
    g = k * dt
    v = [((gx[i] - gx[i - 1]) / g, (gy[i] - gy[i - 1]) / g) for i in range(1, len(gx))]
    a = [math.hypot((v[i][0] - v[i - 1][0]) / g, (v[i][1] - v[i - 1][1]) / g) for i in range(1, len(v))]
    rev, prev = 0, None
    for cx, cy in cmds:
        n = math.hypot(cx, cy)
        if n < REV_FLOOR:
            continue
        cur = (cx / n, cy / n)
        if prev is not None and cur[0] * prev[0] + cur[1] * prev[1] < 0.0:
            rev += 1
        prev = cur
    minutes = (ts[-1] - ts[0]) / 60.0
    n = max(ticks, 1)
    return dict(
        arms=math.sqrt(st.mean(q * q for q in a)), apeak=max(a),
        sat=100.0 * (veh.sat if veh else 0) / max(len(cmds), 1),
        rev=rev / minutes, lag=lag_sum / n, held=100.0 * held_n / n,
        los_vehicle=100.0 * los_v / n, los_planner=100.0 * los_p / n,
        alpha=alpha_sum / n, outside=100.0 * outside / n, exc=exc,
        v_virt=virt_path / max(ts[-1] - ts[0], 1e-9))


_DATA = None


def _job(args):
    model, strategy, seed, duration, P, tm = args
    with open(os.devnull, 'w') as null, contextlib.redirect_stdout(null):
        return model, strategy, seed, run_trial(_DATA, model, strategy, seed, duration, P, tm)


def main():
    global _DATA
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--polygon', default='poly9')
    ap.add_argument('--models', nargs='+', default=['kinematic', 'hexacopter', 'unicycle'],
                    choices=['kinematic', 'hexacopter', 'unicycle'])
    ap.add_argument('--strategies', nargs='+',
                    default=['minmax-alpha', 'minmax-alpha-vis', 'geo-follow', 'naive-dijkstra'])
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--trail-models', nargs='*', default=['unicycle'],
                    help='models that follow the path of the virtual pursuer (ground vehicles); '
                         'the others track its position directly (a vehicle above the walls)')
    ap.add_argument('--duration', type=float, default=180.0, help='seconds per trial')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    for f, d in Params.__dataclass_fields__.items():
        ap.add_argument(f'--{f.replace("_", "-")}', type=float, default=d.default)
    args = ap.parse_args()
    P = Params(**{f: getattr(args, f) for f in Params.__dataclass_fields__})

    import ker_pipeline
    from benchmark.harness import load_poly
    with open(os.devnull, 'w') as null, contextlib.redirect_stdout(null):
        _DATA = ker_pipeline.build(load_poly(args.polygon), renderer=None)

    jobs = [(m, s, seed, args.duration, P, tuple(args.trail_models)) for m in args.models for s in args.strategies
            for seed in range(args.seeds)]
    t0 = time.time()
    res = {}
    with multiprocessing.get_context('fork').Pool(args.workers) as pool:
        for m, s, seed, r in pool.imap_unordered(_job, jobs):
            res.setdefault((m, s), []).append(r)

    cols = [('arms', 'aRMS'), ('apeak', 'aPeak'), ('sat', 'sat%'), ('rev', 'rev/min'), ('lag', 'lag m'),
            ('held', 'held%'), ('los_vehicle', '%LOS veh'), ('los_planner', '%LOS plan'),
            ('alpha', 'alpha'), ('outside', 'outside%'), ('exc', 'exc m'), ('v_virt', 'v_virt')]
    lines = [f'# {args.polygon}  seeds={args.seeds}  duration={args.duration:.0f}s  {P}',
             f'{"model":<11} {"strategy":<17} ' + ' '.join(f'{h:>13}' for _, h in cols), '-' * 170]
    for m in args.models:
        for s in args.strategies:
            rows = res[(m, s)]
            lines.append(f'{m:<11} {s:<17} ' + ' '.join(
                f'{st.mean(r[k] for r in rows):7.2f}±{st.pstdev([r[k] for r in rows]):<5.2f}' for k, _ in cols))
        lines.append('')
    table = '\n'.join(lines)
    print(table)
    out = os.path.join(HERE, 'benchmark_results', time.strftime('%Y%m%d_%H%M%S') + '_dynamics.txt')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        f.write(table + '\n')
    print(f'[{time.time() - t0:.0f}s] saved {out}')


if __name__ == '__main__':
    main()
