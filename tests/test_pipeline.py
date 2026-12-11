"""Unit tests for preprocessing, admissible A* heuristic, collision-free planning, and smoothing."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import SensorPreprocessor
from src.state_space import MarineStateSpace
from src.cost_model import TransitionCostModel
from src.planner import ImprovedAStarPlanner
from src.simulator import SimulationEvaluator, build_synthetic_scenario


def test_outlier_rejection_and_kalman_convergence():
    """Verify impulse spike removal and Kalman position/velocity convergence."""
    rng = np.random.default_rng(123)
    dt = 1.0
    true_vel = 2.5
    n_steps = 80
    true_pos = np.arange(n_steps, dtype=np.float64) * true_vel * dt
    noisy = true_pos + rng.normal(0.0, 1.0, size=n_steps)
    noisy[20] = 1500.0
    noisy[50] = -800.0

    cleaned = SensorPreprocessor.clean_outliers(noisy, window=5)
    assert abs(cleaned[20] - true_pos[20]) < 15.0
    assert abs(cleaned[50] - true_pos[50]) < 15.0

    est_pos, est_vel = SensorPreprocessor.kalman_filter_1d(cleaned, dt=dt, q_var=0.05, r_var=1.0)
    pos_rmse = float(np.sqrt(np.mean((est_pos[20:] - true_pos[20:]) ** 2)))
    assert pos_rmse < 1.2
    assert abs(est_vel[-1] - true_vel) < 0.35


def test_heuristic_admissibility():
    """Verify h(n) <= h*(n) (exact optimal cost-to-go) on a test marine grid."""
    # Small 30x30 grid so we can verify exact optimal cost-to-go from sampled states
    env = MarineStateSpace(area_size=1500.0, grid_dim=30, safety_radius=50.0)
    obs = np.zeros((30, 30), dtype=np.uint8)
    obs[12:18, 13:16] = 1
    env.set_static_obstacles(obs)

    axis = np.linspace(0.0, 1500.0, 10)
    cy, cx = np.meshgrid(axis, axis, indexing="ij")
    u = (0.9 * np.sin(cy / 300.0)).astype(np.float32)
    v = (0.9 * np.cos(cx / 300.0)).astype(np.float32)
    q = np.exp(-((cx - 750.0) ** 2 + (cy - 750.0) ** 2) / (2 * 300.0 ** 2)).astype(np.float32)
    env.update_slow_background_fields(axis, axis, u, v, q)

    cm = TransitionCostModel(grid_res=env.res, geometric_only=False)
    planner = ImprovedAStarPlanner(cm)
    _, min_unit = planner._get_field_cache(env.state_tensor)

    goal = (26, 26)
    sample_starts = [(2, 2), (5, 20), (22, 4), (10, 10), (20, 22)]
    for sr, sc in sample_starts:
        if env.state_tensor[sr, sc, 0] > 0.5:
            continue
        path, optimal_cost = planner.search(env.state_tensor, (sr, sc), goal, init_heading=0.0)
        assert path is not None
        h_val = planner.heuristic(sr, sc, goal[0], goal[1], min_unit)
        assert h_val <= optimal_cost + 1e-6


def test_strict_collision_free_paths_and_smoothing():
    """Verify global A*, closed-loop rollout, and smoothed spline stay strictly collision-free."""
    env, obs_fn, _ = build_synthetic_scenario(seed=7)
    cm = TransitionCostModel(geometric_only=False)
    planner = ImprovedAStarPlanner(cm)

    start_rc, goal_rc = (15, 15), (180, 180)
    path, cost = planner.search(env.state_tensor, start_rc, goal_rc)
    assert path is not None and np.isfinite(cost)

    # Check global A* nodes against inflated obstacle map
    for r, c in path:
        assert env.state_tensor[r, c, 0] < 0.5

    # Check closed-loop dynamic simulation zero collisions
    evaluator = SimulationEvaluator(env, cm, planner)
    res = evaluator.rollout_closed_loop(start_rc, goal_rc, obs_fn)
    assert res is not None and res["success"]
    assert res["collisions"] == 0

    # Check LOS + Cubic Spline smoothed trajectory stays collision-free and reduces sharp turns
    smooth_pts, _ = ImprovedAStarPlanner.cubic_spline_smooth(env.state_tensor, path, grid_res=env.res)
    assert len(smooth_pts) > 2

    rows = np.clip(np.floor(smooth_pts[:, 1] / env.res).astype(int), 0, env.grid_dim - 1)
    cols = np.clip(np.floor(smooth_pts[:, 0] / env.res).astype(int), 0, env.grid_dim - 1)
    assert not np.any(env.state_tensor[rows, cols, 0] > 0.5)

    raw_world = np.column_stack(env.grid_to_world([p[0] for p in path], [p[1] for p in path]))
    kin_raw = ImprovedAStarPlanner.compute_trajectory_kinematics(raw_world, eval_step_m=env.res)
    kin_smooth = ImprovedAStarPlanner.compute_trajectory_kinematics(smooth_pts, eval_step_m=env.res)
    assert kin_smooth["large_angle_turns"] <= kin_raw["large_angle_turns"]
