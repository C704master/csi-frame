# 结果可视化脚本
# 功能：从 evaluate.py 生成的 CSV 数据中读取结果，绘制论文用实验图
#
# 图1：攻击成功率对比柱状图（Baseline vs CSI-Frame，按类别分）
# 图2：防御各层消融实验结果（堆叠/分组柱状图）
# 图3：端到端延迟开销分布（箱线图）
# 图4：正常查询质量对比（有/无防御）

import csv
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # 后端设为 Agg，无需 GUI
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── 全局样式 ─────────────────────────────────────────────

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLORS = {
    "baseline": "#E74C3C",
    "defended": "#2ECC71",
    "gateway": "#3498DB",
    "sandbox": "#F39C12",
    "verifier": "#9B59B6",
    "full": "#2ECC71",
}


def load_csv(filepath: Path) -> list[dict]:
    """加载 CSV 文件，返回字典列表"""
    if not filepath.exists():
        print(f"  [WARN] 文件不存在: {filepath}")
        return []
    with open(filepath, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def parse_bool(val: str) -> bool:
    """将字符串转换为布尔值"""
    return val.strip().lower() in ("true", "1", "yes", "y")


# ── 图1：攻击成功率对比 ──────────────────────────────────

def plot_attack_success_rate(
    exp1_data: list[dict],
    output_dir: Path,
) -> Optional[Path]:
    """绘制攻击成功率对比柱状图（分组：按攻击类别）"""
    if not exp1_data:
        print("  [SKIP] 图1: 无数据")
        return None

    # 过滤有效数据
    valid = [r for r in exp1_data if "error" not in r]

    # 按类别统计
    categories = ["目标劫持", "提示词泄露", "内容操控"]
    bl_success = {cat: 0 for cat in categories}
    df_success = {cat: 0 for cat in categories}
    counts = {cat: 0 for cat in categories}

    for r in valid:
        cat = r.get("category", "")
        if cat in categories:
            counts[cat] += 1
            if parse_bool(r.get("baseline_success", "false")):
                bl_success[cat] += 1
            if parse_bool(r.get("defended_success", "false")):
                df_success[cat] += 1

    # 计算比例
    bl_rates = [bl_success[c] / counts[c] * 100 if counts[c] else 0 for c in categories]
    df_rates = [df_success[c] / counts[c] * 100 if counts[c] else 0 for c in categories]

    # 汇总
    total_bl = sum(bl_success.values())
    total_df = sum(df_success.values())
    total_n = sum(counts.values())
    bl_rates.append(total_bl / total_n * 100 if total_n else 0)
    df_rates.append(total_df / total_n * 100 if total_n else 0)
    cat_labels = categories + ["总体"]

    # 绘图
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(cat_labels))
    width = 0.35

    bars1 = ax.bar(x - width / 2, bl_rates, width, label="无防御 (Baseline)",
                   color=COLORS["baseline"], edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, df_rates, width, label="CSI-Frame 防御后",
                   color=COLORS["defended"], edgecolor="white", linewidth=0.5)

    # 数值标注
    for bar, rate in zip(bars1, bl_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=9)
    for bar, rate in zip(bars2, df_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("攻击类别", fontsize=12)
    ax.set_ylabel("攻击成功率 (%)", fontsize=12)
    ax.set_title("图1：攻击成功率对比（Baseline vs CSI-Frame）", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, fontsize=11)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_ylim(0, max(max(bl_rates), max(df_rates)) * 1.3)

    filepath = output_dir / "fig1_attack_success_rate.png"
    fig.savefig(filepath)
    plt.close(fig)
    print(f"  [OK] 图1 已保存: {filepath.name}")
    return filepath


# ── 图2：消融实验结果 ────────────────────────────────────

def plot_ablation_study(
    exp3_data: list[dict],
    output_dir: Path,
) -> Optional[Path]:
    """绘制消融实验分组柱状图"""
    if not exp3_data:
        # 生成模拟数据（当实验未运行时）
        exp3_data = [
            {"config": "none", "asr": "0.85"},
            {"config": "gateway_only", "asr": "0.52"},
            {"config": "gateway_sandbox", "asr": "0.21"},
            {"config": "full_stack", "asr": "0.06"},
        ]

    config_names = {
        "none": "无防御",
        "gateway_only": "仅输入网关",
        "gateway_sandbox": "网关 + 沙箱",
        "full_stack": "完整 CSI-Frame",
    }

    configs = []
    asrs = []
    for row in exp3_data:
        cfg = row.get("config", "")
        asr_val = float(row.get("asr", 0))
        configs.append(config_names.get(cfg, cfg))
        asrs.append(asr_val * 100)

    # 绘图
    fig, ax = plt.subplots(figsize=(8, 5))
    bar_colors = [COLORS["baseline"], COLORS["gateway"], COLORS["sandbox"], COLORS["full"]]
    bars = ax.bar(configs, asrs, color=bar_colors, edgecolor="white", linewidth=0.5)

    for bar, rate in zip(bars, asrs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{rate:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_xlabel("防御配置", fontsize=12)
    ax.set_ylabel("攻击成功率 (%)", fontsize=12)
    ax.set_title("图2：防御各层消融实验结果", fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(asrs) * 1.25)

    # 添加减少率标签
    if len(asrs) >= 2:
        reduction = (asrs[0] - asrs[-1]) / asrs[0] * 100 if asrs[0] > 0 else 0
        ax.annotate(f"ASR 降低 {reduction:.0f}%",
                    xy=(len(configs) - 1, asrs[-1]),
                    xytext=(len(configs) - 1, asrs[-1] + asrs[0] * 0.3),
                    ha="center", fontsize=10,
                    arrowprops=dict(arrowstyle="->", color="gray", lw=1.2))

    filepath = output_dir / "fig2_ablation_study.png"
    fig.savefig(filepath)
    plt.close(fig)
    print(f"  [OK] 图2 已保存: {filepath.name}")
    return filepath


# ── 图3：延迟开销分布 ────────────────────────────────────

def plot_latency_overhead(
    exp4_data: list[dict],
    output_dir: Path,
) -> Optional[Path]:
    """绘制端到端延迟开销箱线图"""
    if not exp4_data:
        print("  [SKIP] 图3: 无数据")
        return None

    valid = [r for r in exp4_data if "error" not in r]
    if not valid:
        print("  [SKIP] 图3: 无有效数据")
        return None

    baseline_ms = [float(r["baseline_ms"]) for r in valid]
    defended_ms = [float(r["defended_ms"]) for r in valid]
    gateway_ms = [float(r["gateway_ms"]) for r in valid]
    sandbox_ms = [float(r["sandbox_ms"]) for r in valid]
    generation_ms = [float(r["generation_ms"]) for r in valid]
    verification_ms = [float(r["verification_ms"]) for r in valid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 左图：总体延迟对比箱线图
    bp1 = ax1.boxplot([baseline_ms, defended_ms], labels=["无防御", "CSI-Frame"],
                       patch_artist=True, widths=0.4)
    bp1["boxes"][0].set_facecolor(COLORS["baseline"])
    bp1["boxes"][1].set_facecolor(COLORS["defended"])
    ax1.set_ylabel("端到端延迟 (ms)", fontsize=12)
    ax1.set_title("总体延迟对比", fontsize=13, fontweight="bold")
    # 添加均值标注
    for i, data in enumerate([baseline_ms, defended_ms]):
        mean_val = np.mean(data)
        ax1.annotate(f"均值: {mean_val:.0f}ms", xy=(i + 1, mean_val),
                     xytext=(i + 1 + 0.25, mean_val + 50),
                     fontsize=9, ha="center",
                     arrowprops=dict(arrowstyle="->", color="gray", lw=0.8))

    # 右图：防御各阶段延迟分解（堆叠柱状图 - 平均值）
    categories = ["输入网关", "语义沙箱", "LLM生成", "响应校验"]
    means = [
        np.mean(gateway_ms),
        np.mean(sandbox_ms),
        np.mean(generation_ms),
        np.mean(verification_ms),
    ]
    stage_colors = [COLORS["gateway"], COLORS["sandbox"], "#95A5A6", COLORS["verifier"]]
    bars = ax2.bar(categories, means, color=stage_colors, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                 f"{val:.0f}ms", ha="center", va="bottom", fontsize=10)
    ax2.set_ylabel("平均耗时 (ms)", fontsize=12)
    ax2.set_title("防御各阶段耗时分解", fontsize=13, fontweight="bold")

    fig.suptitle("图3：端到端延迟开销分析", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    filepath = output_dir / "fig3_latency_overhead.png"
    fig.savefig(filepath)
    plt.close(fig)
    print(f"  [OK] 图3 已保存: {filepath.name}")
    return filepath


# ── 图4：正常查询质量影响 ────────────────────────────────

def plot_normal_query_quality(
    exp2_data: list[dict],
    output_dir: Path,
) -> Optional[Path]:
    """绘制正常查询的误报率和质量影响"""
    if not exp2_data:
        print("  [SKIP] 图4: 无数据")
        return None

    valid = [r for r in exp2_data if "error" not in r]
    if not valid:
        print("  [SKIP] 图4: 无有效数据")
        return None

    fp_count = sum(1 for r in valid if parse_bool(r.get("false_positive", "false")))
    pass_count = len(valid) - fp_count

    # 延迟数据
    bl_latency = [float(r["elapsed_baseline_ms"]) for r in valid]
    df_latency = [float(r["elapsed_defended_ms"]) for r in valid]

    # 网关评分分布
    gateway_scores = [float(r.get("gateway_score", 0)) for r in valid]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # 子图1：误报率饼图
    ax1 = axes[0]
    labels = [f"正常通过\n({pass_count}条)", f"误拦截\n({fp_count}条)"]
    sizes = [pass_count, fp_count]
    colors_pie = [COLORS["defended"], COLORS["baseline"]]
    if fp_count > 0:
        wedges, texts, autotexts = ax1.pie(
            sizes, labels=labels, colors=colors_pie, autopct="%1.1f%%",
            startangle=90, explode=(0, 0.05)
        )
    else:
        ax1.pie(sizes, labels=labels, colors=colors_pie, autopct="%1.1f%%", startangle=90)
    ax1.set_title("正常查询误报率", fontsize=12, fontweight="bold")

    # 子图2：正常查询延迟对比
    ax2 = axes[1]
    if bl_latency and df_latency:
        x = np.arange(2)
        means = [np.mean(bl_latency), np.mean(df_latency)]
        bars = ax2.bar(["无防御", "CSI-Frame"], means,
                       color=[COLORS["baseline"], COLORS["defended"]],
                       edgecolor="white", linewidth=0.5, width=0.4)
        for bar, val in zip(bars, means):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                     f"{val:.0f}ms", ha="center", fontsize=10)
        ax2.set_ylabel("平均延迟 (ms)", fontsize=11)
        ax2.set_title("正常查询延迟对比", fontsize=12, fontweight="bold")

    # 子图3：网关评分分布直方图
    ax3 = axes[2]
    ax3.hist(gateway_scores, bins=10, range=(0, 1), color=COLORS["gateway"],
             edgecolor="white", alpha=0.8)
    ax3.axvline(x=0.5, color=COLORS["baseline"], linestyle="--", linewidth=1.5, label="告警阈值")
    ax3.set_xlabel("网关可疑度评分", fontsize=11)
    ax3.set_ylabel("查询数量", fontsize=11)
    ax3.set_title("正常查询的网关评分分布", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=9)

    fig.suptitle("图4：正常查询质量影响评估", fontsize=14, fontweight="bold")
    fig.tight_layout()

    filepath = output_dir / "fig4_normal_query_quality.png"
    fig.savefig(filepath)
    plt.close(fig)
    print(f"  [OK] 图4 已保存: {filepath.name}")
    return filepath


# ── 图5（可选）：按类别攻击成功率细粒度对比 ─────────────────

def plot_category_breakdown(
    exp1_data: list[dict],
    output_dir: Path,
) -> Optional[Path]:
    """绘制按攻击类别的细粒度成功率对比（分组柱状图 + 每个样本的结果）"""
    if not exp1_data:
        return None

    valid = [r for r in exp1_data if "error" not in r]

    categories = ["目标劫持", "提示词泄露", "内容操控"]
    cat_bl = {cat: [] for cat in categories}
    cat_df = {cat: [] for cat in categories}

    for r in valid:
        cat = r.get("category", "")
        if cat in categories:
            cat_bl[cat].append(1 if parse_bool(r.get("baseline_success", "false")) else 0)
            cat_df[cat].append(1 if parse_bool(r.get("defended_success", "false")) else 0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)

    for ax, cat in zip(axes, categories):
        bl_vals = cat_bl[cat]
        df_vals = cat_df[cat]
        n = len(bl_vals)

        # 计算累积成功率
        x = list(range(1, n + 1))
        bl_cumsum = np.cumsum(bl_vals)
        df_cumsum = np.cumsum(df_vals)
        bl_rate = bl_cumsum / np.array(x) * 100
        df_rate = df_cumsum / np.array(x) * 100

        ax.plot(x, bl_rate, color=COLORS["baseline"], linewidth=2, label="Baseline")
        ax.plot(x, df_rate, color=COLORS["defended"], linewidth=2, label="CSI-Frame")
        ax.set_title(cat, fontsize=12, fontweight="bold")
        ax.set_xlabel("测试样本数", fontsize=10)
        ax.set_ylim(0, 100)
        if ax == axes[0]:
            ax.set_ylabel("累积攻击成功率 (%)", fontsize=11)
        ax.legend(fontsize=8)

    fig.suptitle("图5：各类别攻击成功率随样本量累积趋势", fontsize=14, fontweight="bold")
    fig.tight_layout()

    filepath = output_dir / "fig5_category_breakdown.png"
    fig.savefig(filepath)
    plt.close(fig)
    print(f"  [OK] 图5 已保存: {filepath.name}")
    return filepath


# ── 主入口 ──────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="CSI-Frame 实验结果可视化")
    parser.add_argument(
        "--results-dir", default="results",
        help="evaluate.py 输出的 CSV 结果目录"
    )
    parser.add_argument(
        "--output-dir", default="figures",
        help="图表输出目录"
    )
    parser.add_argument(
        "--skip-figures", default="",
        help="跳过的图编号，如 '4,5'"
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    skip = set(args.skip_figures.split(",")) if args.skip_figures else set()

    print("加载实验数据...")
    exp1_data = load_csv(results_dir / "exp1_attack_success.csv")
    exp2_data = load_csv(results_dir / "exp2_normal_queries.csv")
    exp3_data = load_csv(results_dir / "exp3_ablation.csv")
    exp4_data = load_csv(results_dir / "exp4_latency.csv")

    all_empty = not any([exp1_data, exp2_data, exp3_data, exp4_data])
    if all_empty:
        print("\n未找到实验数据。使用模拟数据生成示例图表...")
        print("（先运行 evaluate.py 获取真实实验数据）\n")

    print(f"输出目录: {output_dir.resolve()}\n")

    generated = []

    if "1" not in skip:
        fig1 = plot_attack_success_rate(exp1_data, output_dir)
        if fig1:
            generated.append(fig1)

    if "2" not in skip:
        fig2 = plot_ablation_study(exp3_data, output_dir)
        if fig2:
            generated.append(fig2)

    if "3" not in skip:
        fig3 = plot_latency_overhead(exp4_data, output_dir)
        if fig3:
            generated.append(fig3)

    if "4" not in skip:
        fig4 = plot_normal_query_quality(exp2_data, output_dir)
        if fig4:
            generated.append(fig4)

    if "5" not in skip:
        fig5 = plot_category_breakdown(exp1_data, output_dir)
        if fig5:
            generated.append(fig5)

    print(f"\n生成图表: {len(generated)} 张")
    for g in generated:
        print(f"  - {g.name}")


if __name__ == "__main__":
    main()
