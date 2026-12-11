"""Step 5: Closed-loop dynamic simulation, scenario generator, and statistical benchmark."""

import time
import numpy as np
from scipy import stats

from .cost_model import TransitionCostModel
from .planner import ImprovedAStarPlanner
from .state_space import MarineStateSpace


class SimulationEvaluator:
    """Runs closed-loop dynamic obstacle avoidance rollouts and collects KPIs."""

    def __init__(self, state_space, phys_cost_model, planner):
        self.env = state_space
        self.phys_cm = phys_cost_model
        self.planner = planner

    def rollout_closed_loop(self, start_rc, goal_rc, dynamic_obs_fn, max_steps=600):
        curr_rc = start_rc
        curr_heading = float(np.arctan2(goal_rc[0] - start_rc[0], goal_rc[1] - start_rc[1]))
        global_path, _ = self.planner.search(self.env.state_tensor, curr_rc, goal_rc, curr_heading)
        if global_path is None:
            return None

        executed_traj = [curr_rc]
        total_phys_cost = 0.0
        total_energy = 0.0
        total_dist = 0.0
        collisions = 0
        large_turns = 0
        replan_ms = []
        triggered_replan_ms = []

        for step in range(max_steps):
            if curr_rc == goal_rc:
                break

            usv_x = (curr_rc[1] + 0.5) * self.env.res
            usv_y = (curr_rc[0] + 0.5) * self.env.res
            sonar_scans = dynamic_obs_fn(step, usv_x, usv_y, curr_heading)
            self.env.update_realtime_obstacles((usv_x, usv_y, curr_heading), sonar_scans)

            prev_path_ref = global_path
            t0 = time.perf_counter()
            global_path = self.planner.replan_local_window(
                self.env.state_tensor,
                curr_rc,
                curr_heading,
                global_path,
                goal_rc,
                win_half=15,
                static_obs=self.env.static_obs,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            replan_ms.append(elapsed_ms)
            if global_path is not prev_path_ref:
                triggered_replan_ms.append(elapsed_ms)

            if global_path is None or len(global_path) < 2:
                return {"success": False, "collisions": collisions}

            next_rc = global_path[1]
            if next_rc == curr_rc:
                # Hover step waiting for dynamic boat to clear
                executed_traj.append(curr_rc)
                continue

            if self.env.state_tensor[next_rc[0], next_rc[1], 0] > 0.5:
                collisions += 1

            dr, dc = next_rc[0] - curr_rc[0], next_rc[1] - curr_rc[1]
            next_heading = float(np.arctan2(dr, dc))
            step_dist = float(self.env.res * np.hypot(dr, dc))

            if step > 0 and TransitionCostModel.angle_diff(next_heading, curr_heading) > (np.pi / 4.0 + 1e-6):
                large_turns += 1

            step_cost, step_energy = self.phys_cm.evaluate_step_physics(
                self.env.state_tensor,
                curr_rc[0],
                curr_rc[1],
                next_rc[0],
                next_rc[1],
                step_dist,
                curr_heading,
                next_heading,
            )

            total_phys_cost += step_cost
            total_energy += step_energy
            total_dist += step_dist
            curr_rc = next_rc
            curr_heading = next_heading
            executed_traj.append(curr_rc)
            global_path = global_path[1:]

        return {
            "success": curr_rc == goal_rc,
            "collisions": collisions,
            "total_cost": total_phys_cost,
            "total_energy": total_energy,
            "total_dist": total_dist,
            "large_turns": large_turns,
            "avg_replan_ms": float(np.mean(replan_ms)) if replan_ms else 0.0,
            "replan_latencies_ms": replan_ms,
            "triggered_replan_latencies_ms": triggered_replan_ms,
            "trajectory": executed_traj,
        }


def build_synthetic_scenario(seed=42):
    """Generate a 10km x 10km coastal scenario with islands, double-vortex currents, water anomaly, and moving boats."""
    rng = np.random.default_rng(seed)
    env = MarineStateSpace()

    # 1. Static islands/reefs (keep start (15,15) and goal (180,180) clear)
    static_obs = np.zeros((200, 200), dtype=np.uint8)
    for _ in range(6):
        cr, cc = rng.integers(35, 165, size=2)
        rad = rng.integers(5, 11)
        rr, cc_grid = np.ogrid[:200, :200]
        static_obs[(rr - cr) ** 2 + (cc_grid - cc) ** 2 <= rad ** 2] = 1
    env.set_static_obstacles(static_obs)

    # 2. Double-vortex + coastal shear current field + water-quality anomaly hotspot
    coarse_axis = np.linspace(0.0, 10000.0, 25)
    cy, cx = np.meshgrid(coarse_axis, coarse_axis, indexing="ij")

    v1_x, v1_y = rng.uniform(2800.0, 5000.0, size=2)
    v2_x, v2_y = rng.uniform(5200.0, 7400.0, size=2)
    dx1, dy1 = cx - v1_x, cy - v1_y
    dx2, dy2 = cx - v2_x, cy - v2_y
    r2_1 = dx1 ** 2 + dy1 ** 2 + 1.4e6
    r2_2 = dx2 ** 2 + dy2 ** 2 + 1.4e6

    shear_u = float(rng.uniform(-0.25, 0.25))
    shear_v = float(rng.uniform(-0.25, 0.25))
    # Counter-rotating double vortex
    coarse_u = (-0.95 * dy1 / np.sqrt(r2_1) + 0.85 * dy2 / np.sqrt(r2_2) + shear_u + rng.uniform(-0.12, 0.12, cx.shape)).astype(np.float32)
    coarse_v = (0.95 * dx1 / np.sqrt(r2_1) - 0.85 * dx2 / np.sqrt(r2_2) + shear_v + rng.uniform(-0.12, 0.12, cx.shape)).astype(np.float32)

    q_x, q_y = rng.uniform(3000.0, 7000.0, size=2)
    coarse_q = np.exp(-((cx - q_x) ** 2 + (cy - q_y) ** 2) / (2.0 * 1200.0 ** 2)).astype(np.float32)
    env.update_slow_background_fields(coarse_axis, coarse_axis, coarse_u, coarse_v, coarse_q)

    # 3. 3 to 12 dynamic fishing vessels with sonar callback
    n_boats = int(rng.integers(3, 13))
    boats = []
    for _ in range(n_boats):
        bx, by = rng.uniform(2000.0, 8000.0, size=2)
        vx, vy = rng.uniform(-1.5, 1.5, size=2)
        boats.append([float(bx), float(by), float(vx), float(vy)])

    def dynamic_obs_fn(step, usv_x, usv_y, yaw):
        scans = []
        for bx, by, vx, vy in boats:
            cur_x = bx + vx * step * 25.0
            cur_y = by + vy * step * 25.0
            dist = np.hypot(cur_x - usv_x, cur_y - usv_y)
            if dist <= 750.0:  # 750m forward sonar detection radius
                rel_angle = np.arctan2(cur_y - usv_y, cur_x - usv_x) - yaw
                scans.append([dist, rel_angle])
        return np.array(scans, dtype=np.float32) if scans else np.empty((0, 2), dtype=np.float32)

    return env, dynamic_obs_fn, boats


def run_benchmark(n_scenarios=50, start_rc=(15, 15), goal_rc=(180, 180)):
    """Run paired Monte Carlo comparison across Baseline, Pure-Energy Ablation, and Full Improved A*."""
    phys_cm = TransitionCostModel(geometric_only=False)
    ablation_cm = TransitionCostModel(weights=(1.0, 0.0, 0.0, 0.0), geometric_only=False)
    base_cm = TransitionCostModel(geometric_only=True)

    records = []
    all_replan_latencies = []
    triggered_replan_latencies = []
    sample_scenario_data = None

    for seed in range(n_scenarios):
        if (seed + 1) % 10 == 0 or seed == 0:
            print(f"  [Benchmark] 运行场景 {seed + 1}/{n_scenarios} ...", flush=True)
        # Re-instantiate planners per scenario so field cache stays clean and deterministic
        prop_planner = ImprovedAStarPlanner(phys_cm)
        abla_planner = ImprovedAStarPlanner(ablation_cm)
        base_planner = ImprovedAStarPlanner(base_cm)

        env_p, obs_fn, boats = build_synthetic_scenario(seed=seed)
        env_a, _, _ = build_synthetic_scenario(seed=seed)
        env_b, _, _ = build_synthetic_scenario(seed=seed)

        res_p = SimulationEvaluator(env_p, phys_cm, prop_planner).rollout_closed_loop(start_rc, goal_rc, obs_fn)
        res_a = SimulationEvaluator(env_a, phys_cm, abla_planner).rollout_closed_loop(start_rc, goal_rc, obs_fn)
        res_b = SimulationEvaluator(env_b, phys_cm, base_planner).rollout_closed_loop(start_rc, goal_rc, obs_fn)

        if (
            res_p and res_a and res_b
            and res_p["success"] and res_a["success"] and res_b["success"]
        ):
            records.append(
                {
                    "seed": seed,
                    "base_cost": res_b["total_cost"],
                    "abla_cost": res_a["total_cost"],
                    "prop_cost": res_p["total_cost"],
                    "base_energy": res_b["total_energy"],
                    "abla_energy": res_a["total_energy"],
                    "prop_energy": res_p["total_energy"],
                    "base_dist": res_b["total_dist"],
                    "abla_dist": res_a["total_dist"],
                    "prop_dist": res_p["total_dist"],
                    "base_turns": res_b["large_turns"],
                    "abla_turns": res_a["large_turns"],
                    "prop_turns": res_p["large_turns"],
                    "base_collisions": res_b["collisions"],
                    "abla_collisions": res_a["collisions"],
                    "prop_collisions": res_p["collisions"],
                    "prop_replan_ms": res_p["avg_replan_ms"],
                }
            )
            all_replan_latencies.extend(res_p["replan_latencies_ms"])
            triggered_replan_latencies.extend(res_p["triggered_replan_latencies_ms"])

            if seed == 0 or (sample_scenario_data is None):
                # Also compute LOS + Cubic Spline smoothed trajectory on static+final map
                smooth_pts, pruned_rc = ImprovedAStarPlanner.cubic_spline_smooth(
                    env_p.state_tensor, res_p["trajectory"], grid_res=env_p.res
                )
                raw_world = np.column_stack(env_p.grid_to_world(
                    [p[0] for p in res_p["trajectory"]],
                    [p[1] for p in res_p["trajectory"]],
                ))
                kin_raw = ImprovedAStarPlanner.compute_trajectory_kinematics(raw_world, eval_step_m=env_p.res)
                kin_smooth = ImprovedAStarPlanner.compute_trajectory_kinematics(smooth_pts, eval_step_m=env_p.res)

                sample_scenario_data = {
                    "seed": seed,
                    "env": env_p,
                    "boats": boats,
                    "start_rc": start_rc,
                    "goal_rc": goal_rc,
                    "traj_base": res_b["trajectory"],
                    "traj_abla": res_a["trajectory"],
                    "traj_prop": res_p["trajectory"],
                    "smooth_prop_world": smooth_pts,
                    "pruned_prop_rc": pruned_rc,
                    "kin_raw": kin_raw,
                    "kin_smooth": kin_smooth,
                }

    # Paired statistical tests
    base_costs = np.array([r["base_cost"] for r in records])
    abla_costs = np.array([r["abla_cost"] for r in records])
    prop_costs = np.array([r["prop_cost"] for r in records])

    t_p_vs_b = stats.ttest_rel(base_costs, prop_costs)
    w_p_vs_b = stats.wilcoxon(base_costs, prop_costs)
    t_p_vs_a = stats.ttest_rel(abla_costs, prop_costs)
    w_p_vs_a = stats.wilcoxon(abla_costs, prop_costs)

    summary = {
        "n_valid": len(records),
        "n_total": n_scenarios,
        "records": records,
        "all_replan_latencies_ms": np.asarray(all_replan_latencies, dtype=np.float64),
        "triggered_replan_latencies_ms": np.asarray(triggered_replan_latencies, dtype=np.float64),
        "stats": {
            "prop_vs_base_reduction_pct": float(np.mean((base_costs - prop_costs) / base_costs) * 100.0),
            "abla_vs_base_reduction_pct": float(np.mean((base_costs - abla_costs) / base_costs) * 100.0),
            "prop_vs_abla_reduction_pct": float(np.mean((abla_costs - prop_costs) / abla_costs) * 100.0),
            "ttest_prop_vs_base_p": float(t_p_vs_b.pvalue),
            "wilcoxon_prop_vs_base_p": float(w_p_vs_b.pvalue),
            "ttest_prop_vs_abla_p": float(t_p_vs_a.pvalue),
            "wilcoxon_prop_vs_abla_p": float(w_p_vs_a.pvalue),
        },
        "sample_scenario": sample_scenario_data,
    }
    return summary
