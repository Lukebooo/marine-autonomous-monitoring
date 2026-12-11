"""Step 2: 200x200 rasterized marine state-space tensor modeling."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt


class MarineStateSpace:
    """Maintains a 4-channel state tensor [O, u, v, Q] over a 10km x 10km domain."""

    def __init__(self, area_size=10000.0, grid_dim=200, safety_radius=100.0):
        self.area_size = float(area_size)               # 10km x 10km (100 km^2)
        self.grid_dim = int(grid_dim)                   # 200 x 200 = 40,000 nodes
        self.res = self.area_size / self.grid_dim       # Spatial resolution: 50 m/cell
        self.safety_cells = float(safety_radius) / self.res

        # Channels: [Obstacle O, East current u, North current v, Water-quality anomaly Q]
        self.state_tensor = np.zeros((self.grid_dim, self.grid_dim, 4), dtype=np.float32)
        self.static_obs = np.zeros((self.grid_dim, self.grid_dim), dtype=np.uint8)
        self.dynamic_obs = np.zeros((self.grid_dim, self.grid_dim), dtype=np.uint8)

    def world_to_grid(self, x, y):
        """Convert world coordinates (meters) to clipped grid indices (row, col)."""
        col = np.clip(np.floor(np.asarray(x) / self.res).astype(int), 0, self.grid_dim - 1)
        row = np.clip(np.floor(np.asarray(y) / self.res).astype(int), 0, self.grid_dim - 1)
        return row, col

    def grid_to_world(self, row, col):
        """Convert grid cell center indices (row, col) to world coordinates (x, y) in meters."""
        x = (np.asarray(col, dtype=np.float64) + 0.5) * self.res
        y = (np.asarray(row, dtype=np.float64) + 0.5) * self.res
        return x, y

    def set_static_obstacles(self, obs_mask):
        """Set static island/reef occupancy mask and apply EDT safety inflation."""
        self.static_obs = obs_mask.astype(np.uint8)
        dist = distance_transform_edt(self.static_obs == 0)
        self.state_tensor[:, :, 0] = (dist <= self.safety_cells).astype(np.float32)

    def update_slow_background_fields(self, coarse_x, coarse_y, coarse_u, coarse_v, coarse_q):
        """Bilinearly interpolate coarse ocean current and water-quality fields onto 200x200 grid."""
        fine_coords = np.linspace(self.res / 2.0, self.area_size - self.res / 2.0, self.grid_dim)
        grid_y, grid_x = np.meshgrid(fine_coords, fine_coords, indexing="ij")
        query_pts = np.stack([grid_y, grid_x], axis=-1)

        self.state_tensor[:, :, 1] = RegularGridInterpolator(
            (coarse_y, coarse_x), coarse_u, bounds_error=False, fill_value=None
        )(query_pts)
        self.state_tensor[:, :, 2] = RegularGridInterpolator(
            (coarse_y, coarse_x), coarse_v, bounds_error=False, fill_value=None
        )(query_pts)
        self.state_tensor[:, :, 3] = RegularGridInterpolator(
            (coarse_y, coarse_x), coarse_q, bounds_error=False, fill_value=None
        )(query_pts)

    def update_realtime_obstacles(self, usv_pose, sonar_scans, local_win=15):
        """Incrementally refresh a local 30x30 window with polar sonar hits + padded EDT inflation."""
        usv_x, usv_y, yaw = usv_pose
        u_row, u_col = self.world_to_grid(usv_x, usv_y)

        r_min, r_max = max(0, int(u_row) - local_win), min(self.grid_dim, int(u_row) + local_win)
        c_min, c_max = max(0, int(u_col) - local_win), min(self.grid_dim, int(u_col) + local_win)

        pad = int(np.ceil(self.safety_cells)) + 1
        pr_min, pr_max = max(0, r_min - pad), min(self.grid_dim, r_max + pad)
        pc_min, pc_max = max(0, c_min - pad), min(self.grid_dim, c_max + pad)

        local_raw = self.static_obs[pr_min:pr_max, pc_min:pc_max].copy()
        self.dynamic_obs[r_min:r_max, c_min:c_max] = 0

        if len(sonar_scans) > 0:
            r, theta = sonar_scans[:, 0], sonar_scans[:, 1]
            obs_x = usv_x + r * np.cos(yaw + theta)
            obs_y = usv_y + r * np.sin(yaw + theta)
            obs_rows, obs_cols = self.world_to_grid(obs_x, obs_y)

            valid = (obs_rows >= pr_min) & (obs_rows < pr_max) & (obs_cols >= pc_min) & (obs_cols < pc_max)
            local_raw[obs_rows[valid] - pr_min, obs_cols[valid] - pc_min] = 1

            in_win = (obs_rows >= r_min) & (obs_rows < r_max) & (obs_cols >= c_min) & (obs_cols < c_max)
            self.dynamic_obs[obs_rows[in_win], obs_cols[in_win]] = 1

        dist_to_obs = distance_transform_edt(local_raw == 0)
        ir_0, ic_0 = r_min - pr_min, c_min - pc_min
        ir_1, ic_1 = ir_0 + (r_max - r_min), ic_0 + (c_max - c_min)
        self.state_tensor[r_min:r_max, c_min:c_max, 0] = (
            dist_to_obs[ir_0:ir_1, ic_0:ic_1] <= self.safety_cells
        ).astype(np.float32)
