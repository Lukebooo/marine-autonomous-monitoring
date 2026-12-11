"""Step 4: Heading-augmented Improved A*, rolling-window replanning, and LOS + Cubic Spline smoothing."""

import heapq
import math
import numpy as np
from scipy.interpolate import CubicSpline


class ImprovedAStarPlanner:
    """Heading-augmented 3D A* planner with admissible heuristic and path smoothing."""

    def __init__(self, cost_model, v_current_max=1.2, q_max=1.0):
        self.cm = cost_model
        self.default_v_current_max = float(v_current_max)
        self.default_q_max = float(q_max)
        self.min_unit_cost = self._compute_min_unit_cost(self.default_v_current_max, self.default_q_max)
        self._cached_tensor_ref = None
        self._cached_base_costs = None
        self._cached_base_list = None
        self._cached_min_unit_cost = None

    def _compute_min_unit_cost(self, v_current_max, q_max):
        """Compute strictly admissible per-grid-cell lower bound on step cost."""
        if self.cm.geometric_only:
            return 1.0
        v_rel_min = max(0.0, self.cm.v_cruise - v_current_max)
        e_min = self.cm.kd * (v_rel_min ** 3) * self.cm.t0
        raw_h = self.cm.w_e * (e_min / self.cm.e0) + self.cm.w_t * 1.0 - self.cm.w_q * q_max
        if raw_h >= 0.01:
            return float(raw_h)
        # Ensure diagonal steps (length sqrt(2)) with floor cost 0.01 still satisfy h <= cost
        return float(0.01 / np.sqrt(2.0))

    def _get_field_cache(self, state_tensor):
        """Lazily cache vectorized edge base costs and exact admissible lower bound."""
        if self._cached_tensor_ref is state_tensor and self._cached_base_costs is not None:
            return self._cached_base_list, self._cached_min_unit_cost

        if self.cm.geometric_only:
            min_cost = 1.0
        else:
            v_cur_field_max = float(np.max(np.hypot(state_tensor[:, :, 1], state_tensor[:, :, 2])))
            q_field_max = float(np.max(state_tensor[:, :, 3]))
            min_cost = self._compute_min_unit_cost(
                max(self.default_v_current_max, v_cur_field_max),
                max(self.default_q_max, q_field_max),
            )

        base_costs = self.cm.precompute_base_edge_costs(state_tensor)
        base_list = base_costs.tolist()
        self._cached_tensor_ref = state_tensor
        self._cached_base_costs = base_costs
        self._cached_base_list = base_list
        self._cached_min_unit_cost = min_cost
        self.min_unit_cost = min_cost
        return base_list, min_cost

    def invalidate_cache(self):
        self._cached_tensor_ref = None
        self._cached_base_costs = None
        self._cached_base_list = None
        self._cached_min_unit_cost = None

    def heuristic(self, r, c, goal_r, goal_c, min_unit_cost=None):
        unit = self.min_unit_cost if min_unit_cost is None else min_unit_cost
        return float(np.hypot(goal_r - r, goal_c - c)) * unit

    def search(self, state_tensor, start_rc, goal_rc, init_heading=0.0, bounds=None):
        """Search optimal 3D path (row, col, prev_action) within optional bounds.

        Automatically collapses to 2D (row, col) when turn penalty is zero
        (geometric baseline and pure-energy ablation) for an 8x speedup with
        identical optimal solutions.
        """
        H, W, _ = state_tensor.shape
        r_min, r_max, c_min, c_max = bounds if bounds else (0, H, 0, W)
        sr, sc = int(start_rc[0]), int(start_rc[1])
        gr, gc = int(goal_rc[0]), int(goal_rc[1])

        if state_tensor[gr, gc, 0] > 0.5:
            return None, float("inf")

        base_list, min_unit = self._get_field_cache(state_tensor)
        use_flat = (r_max - r_min) * (c_max - c_min) > 4000
        obs_grid = state_tensor[:, :, 0].tolist() if use_flat else state_tensor[:, :, 0]
        actions = self.cm.actions
        n_act = len(actions)
        w_turn_over_pi = self.cm.w_turn / np.pi
        turn_table = self.cm.turn_diff_table.tolist()
        geom_only = self.cm.geometric_only
        no_turn = geom_only or (self.cm.w_turn == 0.0)
        hypot = math.hypot
        heappush = heapq.heappush
        heappop = heapq.heappop
        inf = float("inf")

        if no_turn:
            start_idx = sr * W + sc
            goal_idx = gr * W + gc
            if use_flat:
                best_g = [inf] * (H * W)
                came_from = [-1] * (H * W)
                best_g[start_idx] = 0.0
            else:
                best_g = {start_idx: 0.0}
                came_from = {}

            open_heap = [(float(hypot(gr - sr, gc - sc)) * min_unit, 0.0, sr, sc, start_idx)]
            while open_heap:
                _, g_curr, r, c, curr_idx = heappop(open_heap)
                if curr_idx == goal_idx:
                    path = []
                    k = curr_idx
                    while k != -1:
                        path.append((k // W, k % W))
                        k = came_from[k] if use_flat else came_from.get(k, -1)
                    path.reverse()
                    return path, g_curr

                if g_curr > (best_g[curr_idx] if use_flat else best_g.get(curr_idx, inf)):
                    continue

                obs_row = obs_grid
                bc_rc = base_list[r][c]
                for next_act in range(n_act):
                    dr, dc, _, _ = actions[next_act]
                    nr, nc = r + dr, c + dc
                    if not (r_min <= nr < r_max and c_min <= nc < c_max):
                        continue
                    if obs_row[nr][nc] > 0.5 if use_flat else obs_row[nr, nc] > 0.5:
                        continue

                    raw_cost = bc_rc[next_act]
                    if not geom_only and raw_cost < 0.01:
                        raw_cost = 0.01
                    tentative_g = g_curr + raw_cost
                    n_idx = nr * W + nc
                    prev_best = best_g[n_idx] if use_flat else best_g.get(n_idx, inf)
                    if tentative_g < prev_best:
                        best_g[n_idx] = tentative_g
                        came_from[n_idx] = curr_idx
                        f_new = tentative_g + float(hypot(gr - nr, gc - nc)) * min_unit
                        heappush(open_heap, (f_new, tentative_g, nr, nc, n_idx))
            return None, inf

        # Full 3D heading-augmented search: state_id = ((r * W + c) << 3) | act_id
        init_turns = [self.cm.angle_diff(act[3], init_heading) * w_turn_over_pi for act in actions]
        start_cell = sr * W + sc
        total_cells = H * W

        if use_flat:
            best_g = [inf] * (total_cells * n_act)
            came_from = [-1] * (total_cells * n_act)
        else:
            best_g = {}
            came_from = {}

        # Sentinel -1 for initial heading uses came_from termination
        open_heap = [(float(hypot(gr - sr, gc - sc)) * min_unit, 0.0, sr, sc, -1, -1)]
        best_start_g = 0.0

        while open_heap:
            _, g_curr, r, c, act_id, curr_key = heappop(open_heap)

            if r == gr and c == gc:
                path = [(gr, gc)]
                k = curr_key
                while k != -1:
                    cell = k >> 3
                    path.append((cell // W, cell % W))
                    k = came_from[k] if use_flat else came_from.get(k, -1)
                if path[-1] != (sr, sc):
                    path.append((sr, sc))
                path.reverse()
                return path, g_curr

            if curr_key == -1:
                if g_curr > best_start_g:
                    continue
            else:
                prev_val = best_g[curr_key] if use_flat else best_g.get(curr_key, inf)
                if g_curr > prev_val:
                    continue

            bc_rc = base_list[r][c]
            tt_row = None if act_id < 0 else turn_table[act_id]
            for next_act in range(n_act):
                dr, dc, _, _ = actions[next_act]
                nr, nc = r + dr, c + dc
                if not (r_min <= nr < r_max and c_min <= nc < c_max):
                    continue
                if obs_grid[nr][nc] > 0.5 if use_flat else obs_grid[nr, nc] > 0.5:
                    continue

                turn_pen = init_turns[next_act] if tt_row is None else tt_row[next_act] * w_turn_over_pi
                raw_cost = bc_rc[next_act] + turn_pen
                step_cost = raw_cost if raw_cost > 0.01 else 0.01
                tentative_g = g_curr + step_cost

                n_key = ((nr * W + nc) << 3) | next_act
                prev_best = best_g[n_key] if use_flat else best_g.get(n_key, inf)
                if tentative_g < prev_best:
                    best_g[n_key] = tentative_g
                    came_from[n_key] = curr_key
                    f_new = tentative_g + float(hypot(gr - nr, gc - nc)) * min_unit
                    heappush(open_heap, (f_new, tentative_g, nr, nc, next_act, n_key))

        return None, inf

    @staticmethod
    def _reconstruct_path(came_from, current_key):
        path = [(current_key[0], current_key[1])]
        while current_key in came_from:
            current_key = came_from[current_key]
            path.append((current_key[0], current_key[1]))
        path.reverse()
        return path

    def replan_local_window(
        self, state_tensor, curr_rc, curr_heading, global_path, goal_rc, win_half=15, static_obs=None
    ):
        """Rolling-window local replanning with 3-level fallback (30x30 -> 60x60 -> global -> hover)."""
        H, W, _ = state_tensor.shape
        cr, cc = curr_rc
        r_min, r_max = max(0, cr - win_half), min(H, cr + win_half)
        c_min, c_max = max(0, cc - win_half), min(W, cc + win_half)

        has_valid_goal = bool(global_path) and len(global_path) >= 2 and global_path[-1] == goal_rc
        if has_valid_goal:
            blocked = any(
                state_tensor[pr, pc, 0] > 0.5
                for pr, pc in global_path
                if r_min <= pr < r_max and c_min <= pc < c_max
            )
            if not blocked:
                return global_path

            for half in (win_half, win_half * 2):
                wr_min, wr_max = max(0, cr - half), min(H, cr + half)
                wc_min, wc_max = max(0, cc - half), min(W, cc + half)

                local_goal = None
                merge_idx = len(global_path) - 1
                for idx, (pr, pc) in enumerate(global_path):
                    if wr_min <= pr < wr_max and wc_min <= pc < wc_max and state_tensor[pr, pc, 0] < 0.5:
                        local_goal = (pr, pc)
                        merge_idx = idx

                if local_goal is not None and local_goal != curr_rc:
                    local_detour, _ = self.search(
                        state_tensor,
                        curr_rc,
                        local_goal,
                        curr_heading,
                        bounds=(wr_min, wr_max, wc_min, wc_max),
                    )
                    if local_detour is not None:
                        return local_detour[:-1] + global_path[merge_idx:]

        # Level 3 fallback: global replan (also restores path after a hover step)
        fallback_path, _ = self.search(state_tensor, curr_rc, goal_rc, curr_heading)
        if fallback_path is not None:
            return fallback_path

        # Level 4 safety hold: hover in place if current cell is physically clear
        if static_obs is None or static_obs[cr, cc] == 0:
            return [curr_rc, curr_rc]
        return None

    # ==========================================
    # Path Post-Processing: Line-of-Sight + Cubic Spline
    # ==========================================
    @staticmethod
    def has_line_of_sight(state_tensor, p1_rc, p2_rc, step_size=0.25):
        """Check whether the straight segment between two grid cells is collision-free."""
        H, W, _ = state_tensor.shape
        r1, c1 = p1_rc
        r2, c2 = p2_rc
        dist_cells = float(np.hypot(r2 - r1, c2 - c1))
        if dist_cells < 1e-9:
            return state_tensor[int(r1), int(c1), 0] < 0.5

        n_samples = max(int(np.ceil(dist_cells / step_size)) + 1, 2)
        ts = np.linspace(0.0, 1.0, n_samples)
        rs = r1 + ts * (r2 - r1)
        cs = c1 + ts * (c2 - c1)

        obs = state_tensor[:, :, 0]
        for r_f, c_f in zip(rs, cs):
            r_idx = int(np.clip(np.round(r_f), 0, H - 1))
            c_idx = int(np.clip(np.round(c_f), 0, W - 1))
            if obs[r_idx, c_idx] > 0.5:
                return False
            # Supercover check near half-cell boundaries to avoid diagonal corner cutting
            r_fl = int(np.clip(np.floor(r_f + 1e-6), 0, H - 1))
            r_ce = int(np.clip(np.ceil(r_f - 1e-6), 0, H - 1))
            c_fl = int(np.clip(np.floor(c_f + 1e-6), 0, W - 1))
            c_ce = int(np.clip(np.ceil(c_f - 1e-6), 0, W - 1))
            if obs[r_fl, c_fl] > 0.5 or obs[r_ce, c_ce] > 0.5:
                return False
        return True

    @classmethod
    def line_of_sight_prune(cls, state_tensor, path):
        """Remove redundant zigzag waypoints via greedy Line-of-Sight pruning."""
        if path is None or len(path) <= 2:
            return list(path) if path is not None else []

        # Deduplicate consecutive identical cells (e.g. hover steps)
        dedup = [path[0]]
        for pt in path[1:]:
            if pt != dedup[-1]:
                dedup.append(pt)
        if len(dedup) <= 2:
            return dedup

        pruned = [dedup[0]]
        anchor_idx = 0
        n = len(dedup)
        while anchor_idx < n - 1:
            farthest = anchor_idx + 1
            for probe in range(n - 1, anchor_idx, -1):
                if cls.has_line_of_sight(state_tensor, dedup[anchor_idx], dedup[probe]):
                    farthest = probe
                    break
            pruned.append(dedup[farthest])
            anchor_idx = farthest
        return pruned

    @classmethod
    def cubic_spline_smooth(cls, state_tensor, path, grid_res=50.0, sample_spacing=25.0, safety_check=True):
        """Smooth a discrete grid path using LOS pruning + collision-safe Cubic Spline."""
        if path is None or len(path) < 2:
            return np.empty((0, 2), dtype=np.float64), list(path or [])

        pruned = cls.line_of_sight_prune(state_tensor, path)

        def to_world(rc_list):
            arr = np.asarray(rc_list, dtype=np.float64)
            return np.column_stack([(arr[:, 1] + 0.5) * grid_res, (arr[:, 0] + 0.5) * grid_res])

        anchors = list(pruned)
        H, W, _ = state_tensor.shape
        obs = state_tensor[:, :, 0]

        for _ in range(6):
            pts = to_world(anchors)
            if len(pts) < 3:
                # Linear dense sampling when strictly 2 collinear endpoints remain
                seg_len = float(np.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]))
                n_s = max(int(np.ceil(seg_len / sample_spacing)) + 1, 2)
                t = np.linspace(0.0, 1.0, n_s)[:, None]
                return pts[0] * (1.0 - t) + pts[-1] * t, anchors

            diffs = np.diff(pts, axis=0)
            seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
            s = np.concatenate([[0.0], np.cumsum(seg_lens)])
            total_len = float(s[-1])
            if total_len < 1e-6:
                return pts, anchors

            cs_x = CubicSpline(s, pts[:, 0], bc_type="natural")
            cs_y = CubicSpline(s, pts[:, 1], bc_type="natural")

            n_samples = max(int(np.ceil(total_len / sample_spacing)) + 1, len(pts) * 4)
            s_dense = np.linspace(0.0, total_len, n_samples)
            smooth_pts = np.column_stack([cs_x(s_dense), cs_y(s_dense)])

            if not safety_check:
                return smooth_pts, anchors

            # Verify no spline overshoot enters an inflated obstacle cell
            rows = np.clip(np.floor(smooth_pts[:, 1] / grid_res).astype(int), 0, H - 1)
            cols = np.clip(np.floor(smooth_pts[:, 0] / grid_res).astype(int), 0, W - 1)
            bad_mask = obs[rows, cols] > 0.5
            if not np.any(bad_mask):
                return smooth_pts, anchors

            # Insert segment midpoints to tighten spline near obstacles
            new_anchors = [anchors[0]]
            for a, b in zip(anchors[:-1], anchors[1:]):
                mid = (int(round(0.5 * (a[0] + b[0]))), int(round(0.5 * (a[1] + b[1]))))
                if mid != new_anchors[-1] and mid != b and obs[mid[0], mid[1]] < 0.5:
                    new_anchors.append(mid)
                new_anchors.append(b)
            if len(new_anchors) == len(anchors):
                break
            anchors = new_anchors

        # Safe fallback: dense sampling along collision-free pruned segments
        seg_samples = []
        pts = to_world(pruned)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            d = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            n_s = max(int(np.ceil(d / sample_spacing)), 1)
            t = np.linspace(0.0, 1.0, n_s, endpoint=False)[:, None]
            seg_samples.append(p0 * (1.0 - t) + p1 * t)
        seg_samples.append(pts[-1:])
        return np.vstack(seg_samples), pruned

    @staticmethod
    def compute_trajectory_kinematics(world_points, eval_step_m=50.0):
        """Compute path length, max curvature (1/m), and >45 deg turn count at uniform spacing."""
        pts = np.asarray(world_points, dtype=np.float64)
        if len(pts) < 3:
            length = float(np.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1])) if len(pts) == 2 else 0.0
            return {
                "length_m": length,
                "max_curvature": 0.0,
                "mean_curvature": 0.0,
                "large_angle_turns": 0,
            }

        # Filter zero-length steps
        keep = [pts[0]]
        for p in pts[1:]:
            if np.hypot(p[0] - keep[-1][0], p[1] - keep[-1][1]) > 1e-6:
                keep.append(p)
        pts = np.asarray(keep, dtype=np.float64)
        if len(pts) < 3:
            return {"length_m": 0.0, "max_curvature": 0.0, "mean_curvature": 0.0, "large_angle_turns": 0}

        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = float(s[-1])

        # Resample at uniform arc length so discrete & spline trajectories are comparable
        n_eval = max(int(np.floor(total_len / eval_step_m)) + 1, 3)
        s_eval = np.linspace(0.0, total_len, n_eval)
        x_eval = np.interp(s_eval, s, pts[:, 0])
        y_eval = np.interp(s_eval, s, pts[:, 1])
        resamp = np.column_stack([x_eval, y_eval])

        v = np.diff(resamp, axis=0)
        ds = np.hypot(v[:, 0], v[:, 1])
        headings = np.arctan2(v[:, 1], v[:, 0])
        d_psi = np.abs(np.arctan2(np.sin(np.diff(headings)), np.cos(np.diff(headings))))
        arc_mid = 0.5 * (ds[:-1] + ds[1:])
        curvatures = np.where(arc_mid > 1e-6, d_psi / arc_mid, 0.0)

        # Also check raw turn angles for unsmoothed corner counting
        raw_headings = np.arctan2(diffs[:, 1], diffs[:, 0])
        raw_dpsi = np.abs(np.arctan2(np.sin(np.diff(raw_headings)), np.cos(np.diff(raw_headings))))
        raw_large_turns = int(np.sum(raw_dpsi > (np.pi / 4.0 + 1e-6)))

        # If input is already dense (spline), use resampled turns; for grid paths raw == resampled
        large_turns = raw_large_turns if len(pts) <= n_eval + 2 else int(np.sum(d_psi > (np.pi / 4.0 + 1e-6)))

        return {
            "length_m": total_len,
            "max_curvature": float(np.max(curvatures)) if len(curvatures) > 0 else 0.0,
            "mean_curvature": float(np.mean(curvatures)) if len(curvatures) > 0 else 0.0,
            "large_angle_turns": large_turns,
        }
