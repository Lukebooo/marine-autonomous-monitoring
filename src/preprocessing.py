"""Step 1: Multi-source sensor outlier cleaning and 1D Kalman filtering."""

import numpy as np
import pandas as pd


class SensorPreprocessor:
    """Preprocessor for noisy marine navigation and environmental time series."""

    @staticmethod
    def clean_outliers(raw_series, window=5, sigma_thresh=3.0):
        """Apply sliding-window median filter + robust local 3-sigma (MAD) outlier rejection.

        Using Median Absolute Deviation (MAD) scaled by 1.4826 avoids the small-window
        variance masking effect where an extreme impulse inflates local sample std.
        """
        s = pd.Series(raw_series, dtype=np.float64)
        rolling_med = s.rolling(window=window, center=True, min_periods=1).median()
        abs_dev = (s - rolling_med).abs()
        rolling_mad = abs_dev.rolling(window=window, center=True, min_periods=1).median()

        # Fallback to global MAD if a local window is constant (mad == 0)
        global_mad = float(np.median(abs_dev))
        robust_sigma = 1.4826 * np.where(rolling_mad > 1e-9, rolling_mad, max(global_mad, 1e-9))

        cleaned = np.where(abs_dev.to_numpy() > sigma_thresh * robust_sigma, rolling_med.to_numpy(), s.to_numpy())
        return cleaned

    @staticmethod
    def kalman_filter_1d(z_meas, dt=1.0, q_var=0.1, r_var=2.0):
        """1D constant-velocity kinematic Kalman filter for position and velocity estimation."""
        z_arr = np.asarray(z_meas, dtype=np.float64)
        if len(z_arr) == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

        init_v = (z_arr[1] - z_arr[0]) / dt if len(z_arr) > 1 else 0.0
        x = np.array([[z_arr[0]], [init_v]], dtype=np.float64)
        P = np.eye(2, dtype=np.float64)
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        H = np.array([[1.0, 0.0]], dtype=np.float64)
        Q = np.eye(2, dtype=np.float64) * q_var
        R = np.array([[r_var]], dtype=np.float64)
        eye2 = np.eye(2, dtype=np.float64)

        est_pos = np.empty(len(z_arr), dtype=np.float64)
        est_vel = np.empty(len(z_arr), dtype=np.float64)

        for idx, z in enumerate(z_arr):
            x_pred = F @ x
            P_pred = F @ P @ F.T + Q

            S = H @ P_pred @ H.T + R
            K = P_pred @ H.T @ np.linalg.inv(S)
            x = x_pred + K @ (np.array([[z]]) - H @ x_pred)
            P = (eye2 - K @ H) @ P_pred

            est_pos[idx] = x[0, 0]
            est_vel[idx] = x[1, 0]

        return est_pos, est_vel
