"""Visualization helpers for trajectory comparison and benchmark statistics."""

import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_cache"))
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D


def _configure_fonts():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_trajectory_comparison(sample_data, output_path):
    """Plot double-vortex current field, water-quality heatmap, obstacles, and 3-model trajectory comparison."""
    _configure_fonts()
    env = sample_data["env"]
    res = env.res
    area_km = env.area_size / 1000.0

    fig, ax = plt.subplots(figsize=(10.5, 9.0), dpi=180)

    # 1. Water quality anomaly heatmap
    q_field = env.state_tensor[:, :, 3]
    im = ax.imshow(
        q_field,
        origin="lower",
        extent=[0.0, area_km, 0.0, area_km],
        cmap="YlOrRd",
        alpha=0.58,
        vmin=0.0,
        vmax=max(float(np.max(q_field)), 1e-3),
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cbar.set_label("Water Quality Anomaly Weight $Q$", fontsize=10)

    # 2. Static obstacle inflation boundary and raw islands
    inflated_static = (env.state_tensor[:, :, 0] > 0.5).astype(float)
    ax.contourf(
        np.linspace(0, area_km, env.grid_dim),
        np.linspace(0, area_km, env.grid_dim),
        inflated_static,
        levels=[0.5, 1.5],
        colors=["#95a5a6"],
        alpha=0.35,
    )
    ax.contourf(
        np.linspace(0, area_km, env.grid_dim),
        np.linspace(0, area_km, env.grid_dim),
        env.static_obs.astype(float),
        levels=[0.5, 1.5],
        colors=["#2c3e50"],
        alpha=0.88,
    )

    # 3. Dynamic fishing vessel trajectories (moving obstacle paths)
    n_steps_vis = len(sample_data["traj_prop"])
    for idx, (bx, by, vx, vy) in enumerate(sample_data["boats"]):
        x0, y0 = bx / 1000.0, by / 1000.0
        x1 = (bx + vx * n_steps_vis * 25.0) / 1000.0
        y1 = (by + vy * n_steps_vis * 25.0) / 1000.0
        ax.plot([x0, x1], [y0, y1], color="#8e44ad", linestyle=":", linewidth=1.3, alpha=0.75)
        ax.scatter([x0], [y0], color="#8e44ad", marker="v", s=45, zorder=5)
        safety_circle = Circle((x0, y0), radius=0.10, fill=False, edgecolor="#8e44ad", linestyle="--", linewidth=0.9, alpha=0.55)
        ax.add_patch(safety_circle)

    # 4. Ocean current vector field (quiver downsampled for clarity)
    step_q = 10
    coords_km = (np.arange(0, env.grid_dim, step_q) + 0.5) * res / 1000.0
    qx, qy = np.meshgrid(coords_km, coords_km)
    u_sub = env.state_tensor[::step_q, ::step_q, 1]
    v_sub = env.state_tensor[::step_q, ::step_q, 2]
    ax.quiver(qx, qy, u_sub, v_sub, color="#1f618d", alpha=0.65, scale=22, width=0.0024, headwidth=3.5)

    # 5. Trajectories for the three algorithms + smoothed spline
    def rc_to_km(traj):
        arr = np.asarray(traj, dtype=np.float64)
        return (arr[:, 1] + 0.5) * res / 1000.0, (arr[:, 0] + 0.5) * res / 1000.0

    bx_km, by_km = rc_to_km(sample_data["traj_base"])
    ax_km, ay_km = rc_to_km(sample_data["traj_abla"])
    px_km, py_km = rc_to_km(sample_data["traj_prop"])
    sx_km = sample_data["smooth_prop_world"][:, 0] / 1000.0
    sy_km = sample_data["smooth_prop_world"][:, 1] / 1000.0

    ax.plot(bx_km, by_km, color="#34495e", linestyle="--", linewidth=2.0, label="Baseline Geometric A*", zorder=6)
    ax.plot(ax_km, ay_km, color="#e67e22", linestyle="-.", linewidth=2.0, label="Ablation Pure-Energy A* (No Turn/Time)", zorder=7)
    ax.plot(px_km, py_km, color="#27ae60", linestyle=":", linewidth=1.8, alpha=0.8, label="Improved A* (Discrete Grid)", zorder=8)
    ax.plot(sx_km, sy_km, color="#00b894", linestyle="-", linewidth=2.8, label="Improved A* (LOS + Cubic Spline)", zorder=9)

    # Start and Goal markers
    sx0, sy0 = (sample_data["start_rc"][1] + 0.5) * res / 1000.0, (sample_data["start_rc"][0] + 0.5) * res / 1000.0
    gx0, gy0 = (sample_data["goal_rc"][1] + 0.5) * res / 1000.0, (sample_data["goal_rc"][0] + 0.5) * res / 1000.0
    ax.scatter([sx0], [sy0], color="#2ecc71", edgecolors="black", s=130, marker="o", zorder=11, label="Start (USV)")
    ax.scatter([gx0], [gy0], color="#e74c3c", edgecolors="black", s=160, marker="*", zorder=11, label="Goal")

    # Legend entries for environmental layers
    handles, labels = ax.get_legend_handles_labels()
    handles.extend([
        Patch(facecolor="#2c3e50", alpha=0.88, label="Static Islands / Reefs"),
        Patch(facecolor="#95a5a6", alpha=0.35, label="100m Safety Inflation Zone"),
        Line2D([0], [0], color="#8e44ad", linestyle=":", marker="v", markersize=6, label="Dynamic Vessels & Tracks"),
    ])

    ax.set_xlim(0.0, area_km)
    ax.set_ylim(0.0, area_km)
    ax.set_xlabel("East Distance (km)", fontsize=11)
    ax.set_ylabel("North Distance (km)", fontsize=11)
    ax.set_title(
        f"Sustainable Marine Autonomous Monitoring: Trajectory Comparison (Scenario Seed={sample_data['seed']})",
        fontsize=12.5,
        pad=12,
    )
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(handles=handles, loc="upper left", fontsize=8.5, framealpha=0.92)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_benchmark_stats(summary, output_path):
    """Plot 50-scenario cost boxplot for 3 algorithms and local replanning latency histogram."""
    _configure_fonts()
    records = summary["records"]
    base_costs = [r["base_cost"] for r in records]
    abla_costs = [r["abla_cost"] for r in records]
    prop_costs = [r["prop_cost"] for r in records]
    latencies = summary["all_replan_latencies_ms"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=180)

    # Left: Cost Boxplot
    ax0 = axes[0]
    bp = ax0.boxplot(
        [base_costs, abla_costs, prop_costs],
        tick_labels=["Geometric A*\n(Baseline)", "Pure-Energy A*\n(Ablation)", "Improved A*\n(Full Model)"],
        patch_artist=True,
        widths=0.48,
        medianprops={"color": "#1a1a1a", "linewidth": 1.8},
    )
    colors = ["#95a5a6", "#f39c12", "#27ae60"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    s = summary["stats"]
    ax0.set_ylabel("Integrated Multi-Objective Physical Cost", fontsize=10.5)
    ax0.set_title(
        f"Cost Comparison across {summary['n_valid']} Dynamic Scenarios\n"
        f"Full vs Baseline: -{s['prop_vs_base_reduction_pct']:.2f}% (p={s['ttest_prop_vs_base_p']:.2e})",
        fontsize=11,
    )
    ax0.grid(True, axis="y", linestyle="--", alpha=0.3)

    # Right: Triggered Local Replan Latency Histogram
    ax1 = axes[1]
    trig_lat = summary.get("triggered_replan_latencies_ms", np.empty(0))
    lat_data = trig_lat[trig_lat > 0] if len(trig_lat) > 0 else latencies[latencies > 0]
    p99 = float(np.percentile(lat_data, 99)) if len(lat_data) > 0 else 15.0
    disp_lat = lat_data[lat_data <= max(p99, 15.0)]
    ax1.hist(disp_lat, bins=25, color="#2980b9", edgecolor="white", alpha=0.82)
    mean_ms = float(np.mean(lat_data)) if len(lat_data) > 0 else 0.0
    p95_ms = float(np.percentile(lat_data, 95)) if len(lat_data) > 0 else 0.0
    ax1.axvline(mean_ms, color="#e74c3c", linestyle="--", linewidth=1.8, label=f"Triggered Mean = {mean_ms:.2f} ms")
    ax1.axvline(p95_ms, color="#8e44ad", linestyle=":", linewidth=1.8, label=f"Triggered P95 = {p95_ms:.2f} ms")
    ax1.set_xlabel("Triggered Local Replanning Latency (ms)", fontsize=10.5)
    ax1.set_ylabel("Replan Event Count", fontsize=10.5)
    ax1.set_title("Local Dynamic Obstacle Replanning Latency Distribution", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(fontsize=9.5)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
