"""Main execution pipeline for Sustainable Marine Autonomous Monitoring."""

import os
import numpy as np
import pandas as pd

from src.preprocessing import SensorPreprocessor
from src.simulator import run_benchmark
from src.visualization import plot_benchmark_stats, plot_trajectory_comparison


def run_full_pipeline(n_scenarios=50, output_dir="outputs"):
    print("=" * 72)
    print("可持续海洋智能自主监测与动态节能路径规划系统 - 全流程仿真")
    print("=" * 72)

    # Step 1: Multi-source sensor outlier cleaning + 1D Kalman filter
    rng = np.random.default_rng(2026)
    true_pos = np.linspace(0.0, 500.0, 50)
    raw_gps = true_pos + rng.normal(0.0, 1.5, 50)
    raw_gps[15] = 999.0  # Inject impulse outlier
    cleaned_gps = SensorPreprocessor.clean_outliers(raw_gps, window=5)
    est_p, est_v = SensorPreprocessor.kalman_filter_1d(cleaned_gps, dt=1.0)
    print(
        f"[Step 1] 脉冲野值已剔除 (raw[15]={raw_gps[15]:.1f}m -> cleaned[15]={cleaned_gps[15]:.2f}m) | "
        f"卡尔曼平滑终值位置={est_p[-1]:.2f}m, 估计航速={est_v[-1]:.2f}m/s"
    )

    # Step 2-5: 50-scenario Monte Carlo simulation & Ablation Study
    summary = run_benchmark(n_scenarios=n_scenarios)
    records = summary["records"]
    df = pd.DataFrame(records)

    print(f"\n[Step 2-5] 有效完成动态多船交叉场景: {summary['n_valid']}/{summary['n_total']} 组")

    # Summary Table across 3 models
    rows = []
    for name, prefix in [
        ("传统几何最短路径 A* (Baseline)", "base"),
        ("纯能耗消融 A* (无转向/时间惩罚)", "abla"),
        ("完整改进 A* (Proposed)", "prop"),
    ]:
        cost_col = df[f"{prefix}_cost"]
        dist_col = df[f"{prefix}_dist"]
        energy_col = df[f"{prefix}_energy"] / 1e3  # kJ
        turn_col = df[f"{prefix}_turns"]
        coll_col = df[f"{prefix}_collisions"]
        base_cost_mean = df["base_cost"].mean()
        base_dist_mean = df["base_dist"].mean()

        rows.append(
            {
                "算法模型": name,
                "综合代价均值±标准差": f"{cost_col.mean():.2f} ± {cost_col.std(ddof=1):.2f}",
                "降本幅度(%)": f"{(1.0 - cost_col.mean() / base_cost_mean) * 100.0:+.2f}%",
                "推进能耗(kJ)": f"{energy_col.mean():.1f} ± {energy_col.std(ddof=1):.1f}",
                "航程(m) / 增幅": f"{dist_col.mean():.1f} ({(dist_col.mean() / base_dist_mean - 1.0) * 100.0:+.2f}%)",
                "急转弯(>45°)次数": f"{turn_col.mean():.2f}",
                "总碰撞次数": int(coll_col.sum()),
            }
        )

    table_df = pd.DataFrame(rows)
    print("\n--- 三方同场景消融与基准对比统计表 ---")
    print(table_df.to_string(index=False))

    st = summary["stats"]
    print("\n--- 统计显著性检验 (配对检验) ---")
    print(
        f"完整改进 A* vs 传统几何 A*: 综合能耗成本平均降低 {st['prop_vs_base_reduction_pct']:.2f}% | "
        f"配对 t 检验 p = {st['ttest_prop_vs_base_p']:.2e}, Wilcoxon 检验 p = {st['wilcoxon_prop_vs_base_p']:.2e}"
    )
    print(
        f"完整改进 A* vs 纯能耗消融 A*: 综合代价变化 {st['prop_vs_abla_reduction_pct']:+.2f}% | "
        f"配对 t 检验 p = {st['ttest_prop_vs_abla_p']:.2e}, Wilcoxon 检验 p = {st['wilcoxon_prop_vs_abla_p']:.2e}"
    )

    lat = summary["all_replan_latencies_ms"]
    t_lat = summary["triggered_replan_latencies_ms"]
    print(
        f"单步避障检测平均耗时: {np.mean(lat):.2f} ms (全步均摊 P95: {np.percentile(lat, 95):.2f} ms)"
    )
    if len(t_lat) > 0:
        print(
            f"触发局部重规划单次耗时 (N={len(t_lat)} 次避障事件): "
            f"均值 {np.mean(t_lat):.2f} ms, 中位数 {np.median(t_lat):.2f} ms, P95 {np.percentile(t_lat, 95):.2f} ms"
        )

    # Path smoothing kinematics comparison
    sample = summary["sample_scenario"]
    if sample is not None:
        kr = sample["kin_raw"]
        ks = sample["kin_smooth"]
        print("\n--- 路径后处理平滑前后运动学对比 (典型场景 Seed=0) ---")
        print(
            f"平滑前 (离散网格): 航程={kr['length_m']:.1f}m, 最大曲率={kr['max_curvature']:.5f} m^-1, "
            f"大角度(>45°)转弯={kr['large_angle_turns']} 次"
        )
        print(
            f"平滑后 (LOS+CubicSpline): 航程={ks['length_m']:.1f}m, 最大曲率={ks['max_curvature']:.5f} m^-1, "
            f"大角度(>45°)转弯={ks['large_angle_turns']} 次"
        )

        # Visualizations
        os.makedirs(output_dir, exist_ok=True)
        traj_path = os.path.join(output_dir, "trajectory_comparison.png")
        bench_path = os.path.join(output_dir, "benchmark_stats.png")
        plot_trajectory_comparison(sample, traj_path)
        plot_benchmark_stats(summary, bench_path)
        print(f"\n[Outputs] 可视化图表已保存:\n  - {os.path.abspath(traj_path)}\n  - {os.path.abspath(bench_path)}")

    return summary


if __name__ == "__main__":
    run_full_pipeline()
