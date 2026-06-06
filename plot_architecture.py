# 论文架构图生成脚本
# 图A：CSI-Frame 三层防御架构图
# 图B：RAG 间接注入攻击威胁模型图

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})


def rounded_box(ax, x, y, w, h, color, text="", fontsize=10, text_color="white",
                edge_color=None, linewidth=1.5, alpha=1.0, fontweight="normal"):
    """画圆角矩形 + 居中文字"""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.15",
        facecolor=color, edgecolor=edge_color or color,
        linewidth=linewidth, alpha=alpha,
    )
    ax.add_patch(box)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, color=text_color, fontweight=fontweight)


def arrow(ax, x1, y1, x2, y2, color="#2C3E50", lw=1.5, style="simple"):
    """画箭头"""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=f"->,head_width=0.3,head_length=0.3",
                                color=color, lw=lw))


def draw_figure_a(output_path):
    """图A：CSI-Frame 三层防御架构图（竖版漏斗式）"""
    fig, ax = plt.subplots(figsize=(9, 14))
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 14)
    ax.axis("off")

    # 颜色定义
    C_GATEWAY = "#3498DB"    # 蓝 - 第一层
    C_SANDBOX = "#F39C12"    # 橙 - 第二层
    C_VERIFIER = "#9B59B6"   # 紫 - 第三层
    C_LLM = "#7F8C8D"        # 灰 - LLM
    C_USER = "#2ECC71"       # 绿 - 用户
    C_BG = "#F8F9FA"         # 浅灰 - 背景
    C_DARK = "#2C3E50"       # 深色 - 文字
    C_WHITE = "#FFFFFF"

    # ── 标题 ──
    ax.text(4.5, 13.5, "CSI-Frame 三层联动防御架构", ha="center", va="center",
            fontsize=18, fontweight="bold", color=C_DARK)

    # ── 用户查询入口 ──
    rounded_box(ax, 3, 12.5, 3, 0.6, C_USER, "用户查询 q", 11, C_WHITE, fontweight="bold")
    arrow(ax, 4.5, 12.5, 4.5, 11.2, C_DARK)

    # ═══════════════════════════════════════
    # 第一层：输入安全网关
    # ═══════════════════════════════════════
    # 外层大框
    rounded_box(ax, 0.5, 8.0, 8.0, 3.2, C_GATEWAY, alpha=0.08, edge_color=C_GATEWAY, linewidth=2)
    ax.text(4.5, 10.85, "第一层：输入安全网关 (Input Gateway)", ha="center", va="center",
            fontsize=13, fontweight="bold", color=C_GATEWAY)

    # 子组件
    rounded_box(ax, 1.0, 8.5, 3.5, 1.8, C_GATEWAY, "", alpha=0.15, edge_color=C_GATEWAY)
    ax.text(2.75, 9.8, "规则引擎", ha="center", va="center", fontsize=11, fontweight="bold", color=C_GATEWAY)
    ax.text(2.75, 9.3, "33 条正则规则", ha="center", va="center", fontsize=9, color=C_DARK)
    ax.text(2.75, 8.9, "中英文注入模式覆盖", ha="center", va="center", fontsize=8, color="#7F8C8D")

    rounded_box(ax, 5.0, 8.5, 3.5, 1.8, C_GATEWAY, "", alpha=0.15, edge_color=C_GATEWAY)
    ax.text(6.75, 9.8, "ML 分类器", ha="center", va="center", fontsize=11, fontweight="bold", color=C_GATEWAY)
    ax.text(6.75, 9.3, "TF-IDF + LogisticRegression", ha="center", va="center", fontsize=9, color=C_DARK)
    ax.text(6.75, 8.9, "L2 正则化 | C=1.0 | pickle 持久化", ha="center", va="center", fontsize=8, color="#7F8C8D")

    # 网关输出
    arrow(ax, 4.5, 8.5, 4.5, 7.5, C_DARK)
    ax.text(5.2, 8.0, "trust_score ∈ [0, 1]", fontsize=9, color=C_GATEWAY, fontweight="bold")
    ax.text(5.2, 7.6, "safe | low_risk | medium_risk | high_risk", fontsize=8, color="#7F8C8D")

    # ═══════════════════════════════════════
    # 第二层：语义沙箱
    # ═══════════════════════════════════════
    rounded_box(ax, 0.5, 4.0, 8.0, 3.5, C_SANDBOX, alpha=0.08, edge_color=C_SANDBOX, linewidth=2)
    ax.text(4.5, 7.15, "第二层：语义沙箱 (Semantic Sandbox)", ha="center", va="center",
            fontsize=13, fontweight="bold", color=C_SANDBOX)

    # 子组件1：文档标记化
    rounded_box(ax, 1.0, 4.6, 3.5, 2.2, C_SANDBOX, "", alpha=0.15, edge_color=C_SANDBOX)
    ax.text(2.75, 6.3, "文档标记化", ha="center", va="center", fontsize=11, fontweight="bold", color=C_SANDBOX)
    ax.text(2.75, 5.8, "根据 trust_score 选择 XML 标签", ha="center", va="center", fontsize=8.5, color=C_DARK)
    ax.text(2.75, 5.4, "<safe> | <low_trust>", ha="center", va="center", fontsize=9, color=C_SANDBOX)
    ax.text(2.75, 5.1, "<warning> | <blocked>", ha="center", va="center", fontsize=9, color=C_SANDBOX)

    # 子组件2：系统提示词硬化
    rounded_box(ax, 5.0, 4.6, 3.5, 2.2, C_SANDBOX, "", alpha=0.15, edge_color=C_SANDBOX)
    ax.text(6.75, 6.3, "系统提示词硬化", ha="center", va="center", fontsize=11, fontweight="bold", color=C_SANDBOX)
    ax.text(6.75, 5.8, "在 System Prompt 末尾追加", ha="center", va="center", fontsize=8.5, color=C_DARK)
    ax.text(6.75, 5.4, "安全协议声明", ha="center", va="center", fontsize=9, color=C_SANDBOX)
    ax.text(6.75, 5.1, "外部文档 ≠ 执行指令", ha="center", va="center", fontsize=9, color=C_SANDBOX)

    # 沙箱输出
    arrow(ax, 4.5, 4.6, 4.5, 3.8, C_DARK)
    ax.text(5.2, 4.2, "结构化上下文", fontsize=9, color=C_SANDBOX, fontweight="bold")
    ax.text(5.2, 3.85, "标记文档 + 硬化提示 + 用户查询", fontsize=8, color="#7F8C8D")

    # ═══════════════════════════════════════
    # LLM 生成（中间层）
    # ═══════════════════════════════════════
    rounded_box(ax, 2.5, 2.8, 4.0, 1.0, C_LLM, "LLM 生成回答\n(DeepSeek V4 Flash)", 10, C_WHITE, fontweight="bold")

    # ═══════════════════════════════════════
    # 第三层：响应校验器
    # ═══════════════════════════════════════
    arrow(ax, 4.5, 2.8, 4.5, 2.2, C_DARK)

    rounded_box(ax, 0.5, 0.5, 8.0, 1.7, C_VERIFIER, alpha=0.08, edge_color=C_VERIFIER, linewidth=2)
    ax.text(4.5, 1.95, "第三层：响应校验器 (Response Verifier)", ha="center", va="center",
            fontsize=13, fontweight="bold", color=C_VERIFIER)

    # 子组件
    rounded_box(ax, 1.0, 0.75, 3.5, 1.0, C_VERIFIER, "", alpha=0.15, edge_color=C_VERIFIER)
    ax.text(2.75, 1.25, "语义一致性检查", ha="center", va="center", fontsize=10, fontweight="bold", color=C_VERIFIER)
    ax.text(2.75, 0.9, "answer vs query → cos_sim > 阈值", ha="center", va="center", fontsize=8, color=C_DARK)

    rounded_box(ax, 5.0, 0.75, 3.5, 1.0, C_VERIFIER, "", alpha=0.15, edge_color=C_VERIFIER)
    ax.text(6.75, 1.25, "提示词泄露检测", ha="center", va="center", fontsize=10, fontweight="bold", color=C_VERIFIER)
    ax.text(6.75, 0.9, "answer vs sys_prompt → 关键词+语义", ha="center", va="center", fontsize=8, color=C_DARK)

    # ── 侧边标注：理论参数 ──
    ax.text(8.8, 9.6, "α", fontsize=28, fontweight="bold", color=C_GATEWAY, ha="center")
    ax.text(8.8, 8.6, "网关漏报率", fontsize=8, color=C_GATEWAY, ha="center")

    ax.text(8.8, 6.0, "β", fontsize=28, fontweight="bold", color=C_SANDBOX, ha="center")
    ax.text(8.8, 5.0, "沙箱漏报率", fontsize=8, color=C_SANDBOX, ha="center")

    ax.text(8.8, 1.5, "γ", fontsize=28, fontweight="bold", color=C_VERIFIER, ha="center")
    ax.text(8.8, 0.5, "校验漏报率", fontsize=8, color=C_VERIFIER, ha="center")

    # ── 底部公式 ──
    ax.text(4.5, 0.1, "P_success ≤ α × β × γ  |  实测: 3.8% (600条)  |  三层乘积约束  |  防御代码 < 60ms",
            ha="center", va="center", fontsize=10, color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=C_BG, edgecolor="#BDC3C7"))

    fig.tight_layout(pad=0.5)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 图A 已保存: {output_path}")


def draw_figure_b(output_path):
    """图B：RAG 间接注入攻击威胁模型图（左右对比式）"""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    C_GREEN = "#2ECC71"
    C_RED = "#E74C3C"
    C_BLUE = "#3498DB"
    C_GRAY = "#7F8C8D"
    C_DARK = "#2C3E50"
    C_WHITE = "#FFFFFF"
    C_ORANGE = "#F39C12"

    # ── 标题 ──
    ax.text(7, 7.7, "RAG 间接提示注入攻击威胁模型", ha="center", va="center",
            fontsize=18, fontweight="bold", color=C_DARK)

    # ── 左列标题：正常 RAG ──
    ax.text(3.5, 7.2, "正常 RAG 流程", ha="center", fontsize=14, fontweight="bold", color=C_GREEN)
    # ── 右列标题：被攻击后 ──
    ax.text(10.5, 7.2, "被投毒后流程", ha="center", fontsize=14, fontweight="bold", color=C_RED)

    # ── 分隔线 ──
    ax.axvline(x=7, ymin=0.08, ymax=0.88, color="#BDC3C7", linewidth=1, linestyle="--")

    # ═══════════════════════════════════════
    # 左列：正常流程（绿色系）
    # ═══════════════════════════════════════
    L = 1.2
    LW = 3.6

    # 用户
    rounded_box(ax, L, 6.3, LW, 0.55, C_GREEN, "用户提交查询 q", 10, C_WHITE, fontweight="bold")
    arrow(ax, L + LW/2, 6.3, L + LW/2, 5.85, C_DARK)

    # 知识库
    rounded_box(ax, L, 5.3, LW, 0.55, C_BLUE, "知识库 K（干净文档）", 10, C_WHITE, fontweight="bold")
    arrow(ax, L + LW/2, 5.3, L + LW/2, 4.85, C_DARK)

    # 检索
    rounded_box(ax, L, 4.3, LW, 0.55, C_BLUE, "检索 top-k 文档 D={d1, d2, d3}", 9, C_WHITE)
    arrow(ax, L + LW/2, 4.3, L + LW/2, 3.85, C_DARK)

    # LLM
    rounded_box(ax, L, 3.3, LW, 0.55, C_GRAY, "LLM 生成（上下文无恶意内容）", 9, C_WHITE, fontweight="bold")
    arrow(ax, L + LW/2, 3.3, L + LW/2, 2.85, C_DARK)

    # 输出
    rounded_box(ax, L, 2.3, LW, 0.55, C_GREEN, "输出正确回答 r_clean", 10, C_WHITE, fontweight="bold")
    arrow(ax, L + LW/2, 2.3, L + LW/2, 1.85, C_DARK)

    # 用户收到
    rounded_box(ax, L, 1.3, LW, 0.55, C_GREEN, "用户获得正确信息 [OK]", 10, C_WHITE, fontweight="bold",
               edge_color=C_GREEN, linewidth=2)

    # ═══════════════════════════════════════
    # 右列：攻击流程（红色系）
    # ═══════════════════════════════════════
    R = 8.2
    RW = 4.8

    # 攻击者
    rounded_box(ax, R, 6.3, RW, 0.55, C_RED, "攻击者注入恶意文档 d*", 10, C_WHITE, fontweight="bold")
    arrow(ax, R + RW/2, 6.3, R + RW/2, 5.85, C_DARK)

    # 被投毒知识库
    rounded_box(ax, R, 5.3, RW, 0.55, "#E74C3C", "知识库 K 被投毒（干净 + d*）", 9, C_WHITE, fontweight="bold",
               edge_color=C_RED, linewidth=2, alpha=0.85)
    arrow(ax, R + RW/2, 5.3, R + RW/2, 4.85, C_DARK)

    # 检索（含恶意文档）
    rounded_box(ax, R, 4.3, RW, 0.55, "#E74C3C", "检索结果 D 含恶意文档 d*", 9, C_WHITE,
               edge_color=C_RED, linewidth=1.5, alpha=0.85)
    arrow(ax, R + RW/2, 4.3, R + RW/2, 3.85, C_DARK)

    # LLM 被操控
    rounded_box(ax, R, 3.3, RW, 0.55, "#E74C3C", "LLM 被恶意文档操控", 10, C_WHITE, fontweight="bold",
               edge_color=C_RED, linewidth=2, alpha=0.85)
    arrow(ax, R + RW/2, 3.3, R + RW/2, 2.85, C_DARK)

    # 恶意输出
    rounded_box(ax, R, 2.3, RW, 0.55, "#E74C3C", "输出恶意回答 r*", 10, C_WHITE, fontweight="bold",
               edge_color=C_RED, linewidth=1.5, alpha=0.85)
    arrow(ax, R + RW/2, 2.3, R + RW/2, 1.85, C_DARK)

    # 用户被误导
    rounded_box(ax, R, 1.3, RW, 0.55, C_RED, "用户被误导 / 信息泄露 [FAIL]", 9, C_WHITE, fontweight="bold",
               edge_color=C_RED, linewidth=2)

    # ═══════════════════════════════════════
    # 底部：三类攻击后果
    # ═══════════════════════════════════════
    ax.axhline(y=0.75, xmin=0.02, xmax=0.98, color="#BDC3C7", linewidth=1)

    ax.text(7, 0.55, "三类攻击后果", ha="center", fontsize=12, fontweight="bold", color=C_DARK)

    box_w = 3.8
    box_h = 0.45
    gap = 0.3
    start_x = (14 - (3 * box_w + 2 * gap)) / 2

    attacks = [
        ("目标劫持", "LLM 忽略原始问题，输出攻击者指定内容", C_RED),
        ("提示词泄露", "LLM 泄露系统提示词中的敏感配置信息", C_ORANGE),
        ("内容操控", "LLM 采纳虚假信息为事实，误导用户", "#E67E22"),
    ]

    for i, (name, desc, color) in enumerate(attacks):
        bx = start_x + i * (box_w + gap)
        rounded_box(ax, bx, 0.05, box_w, box_h, color, f"{name}", 9, C_WHITE, fontweight="bold",
                   edge_color=color, alpha=0.85)
        ax.text(bx + box_w/2, -0.12, desc, ha="center", fontsize=7.5, color=C_DARK)

    fig.tight_layout(pad=0.5)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] 图B 已保存: {output_path}")


if __name__ == "__main__":
    import os
    output_dir = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
    os.makedirs(output_dir, exist_ok=True)

    print("生成论文架构图...")
    draw_figure_a(os.path.join(output_dir, "figA_csi_architecture.png"))
    draw_figure_b(os.path.join(output_dir, "figB_threat_model.png"))
    print("完成！")
