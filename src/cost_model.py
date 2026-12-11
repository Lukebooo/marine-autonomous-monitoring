"""Step 3: Discrete 8-connected state transitions and hydrodynamic propulsion cost model."""

import numpy as np


class TransitionCostModel:
    """Computes hydrodynamic propulsion energy and multi-objective transition costs."""

    def __init__(
        self,
        grid_res=50.0,
        v_cruise=2.0,
        kd=15.0,
        weights=(0.55, 0.20, 0.15, 0.10),
        geometric_only=False,
    ):
        self.res = float(grid_res)
        self.v_cruise = float(v_cruise)
        self.kd = float(kd)
        self.w_e, self.w_t, self.w_turn, self.w_q = [float(w) for w in weights]
        self.geometric_only = bool(geometric_only)

        self.actions = []
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                dist = self.res * float(np.hypot(dr, dc))
                heading = float(np.arctan2(dr, dc))
                self.actions.append((dr, dc, dist, heading))

        self.t0 = self.res / self.v_cruise
        self.e0 = self.kd * (self.v_cruise ** 3) * self.t0

        # Precomputed 8x8 angular difference lookup table (action_id -> action_id)
        n_act = len(self.actions)
        self.turn_diff_table = np.zeros((n_act, n_act), dtype=np.float64)
        for i, (_, _, _, h_i) in enumerate(self.actions):
            for j, (_, _, _, h_j) in enumerate(self.actions):
                self.turn_diff_table[i, j] = self.angle_diff(h_j, h_i)

    @staticmethod
    def angle_diff(a, b):
        diff = a - b
        return float(np.abs(np.arctan2(np.sin(diff), np.cos(diff))))

    def evaluate_step_physics(self, state_tensor, r, c, nr, nc, dist, curr_heading, next_heading):
        """Compute single-step propulsion energy (J) and regularized physical cost."""
        u_avg = 0.5 * (float(state_tensor[r, c, 1]) + float(state_tensor[nr, nc, 1]))
        v_avg = 0.5 * (float(state_tensor[r, c, 2]) + float(state_tensor[nr, nc, 2]))

        vg_x = self.v_cruise * np.cos(next_heading)
        vg_y = self.v_cruise * np.sin(next_heading)
        v_rel = np.hypot(vg_x - u_avg, vg_y - v_avg)

        dt = dist / self.v_cruise
        e_prop = self.kd * (v_rel ** 3) * dt
        d_psi = self.angle_diff(next_heading, curr_heading)
        q_val = float(state_tensor[nr, nc, 3])

        phys_cost = max(
            self.w_e * (e_prop / self.e0)
            + self.w_t * (dt / self.t0)
            + self.w_turn * (d_psi / np.pi)
            - self.w_q * q_val,
            0.01,
        )
        return float(phys_cost), float(e_prop)

    def precompute_base_edge_costs(self, state_tensor):
        """Vectorized precomputation of action transition costs (excluding turn penalty) over HxWx8."""
        H, W, _ = state_tensor.shape
        n_act = len(self.actions)
        base_costs = np.full((H, W, n_act), np.inf, dtype=np.float64)
        u_field = state_tensor[:, :, 1].astype(np.float64)
        v_field = state_tensor[:, :, 2].astype(np.float64)
        q_field = state_tensor[:, :, 3].astype(np.float64)

        for act_id, (dr, dc, dist, next_heading) in enumerate(self.actions):
            r_src = slice(max(0, -dr), H - max(0, dr))
            c_src = slice(max(0, -dc), W - max(0, dc))
            r_dst = slice(max(0, dr), H - max(0, -dr))
            c_dst = slice(max(0, dc), W - max(0, -dc))

            if self.geometric_only:
                base_costs[r_src, c_src, act_id] = dist / self.res
                continue

            u_avg = 0.5 * (u_field[r_src, c_src] + u_field[r_dst, c_dst])
            v_avg = 0.5 * (v_field[r_src, c_src] + v_field[r_dst, c_dst])
            vg_x = self.v_cruise * np.cos(next_heading)
            vg_y = self.v_cruise * np.sin(next_heading)
            v_rel = np.hypot(vg_x - u_avg, vg_y - v_avg)

            dt = dist / self.v_cruise
            e_prop = self.kd * (v_rel ** 3) * dt
            q_val = q_field[r_dst, c_dst]
            base_costs[r_src, c_src, act_id] = (
                self.w_e * (e_prop / self.e0)
                + self.w_t * (dt / self.t0)
                - self.w_q * q_val
            )

        return base_costs

    def get_valid_transitions(self, state_tensor, row, col, curr_heading):
        """Return valid 8-neighborhood transitions for a grid cell."""
        H, W, _ = state_tensor.shape
        transitions = []

        for act_id, (dr, dc, dist, next_heading) in enumerate(self.actions):
            nr, nc = row + dr, col + dc
            if not (0 <= nr < H and 0 <= nc < W) or state_tensor[nr, nc, 0] > 0.5:
                continue

            if self.geometric_only:
                step_cost = dist / self.res
                e_prop = 0.0
            else:
                step_cost, e_prop = self.evaluate_step_physics(
                    state_tensor, row, col, nr, nc, dist, curr_heading, next_heading
                )

            transitions.append(
                {
                    "next_state": (nr, nc, next_heading),
                    "action_id": act_id,
                    "cost": step_cost,
                    "energy": e_prop,
                }
            )
        return transitions
