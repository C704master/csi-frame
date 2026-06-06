# CSI-Frame 集成入口
# 功能：串联三层防御（输入安全网关 → 语义沙箱 → 响应校验），实现评分传递与动态联动
# 核心创新：三层之间的"评分传递与动态联动"机制

import time
from dataclasses import dataclass, field
from typing import Optional

from input_gateway import InputGateway
from semantic_sandbox import SemanticSandbox, SandboxLevel
from response_verifier import ResponseVerifier
from rag_pipeline import RAGPipeline


@dataclass
class DefenseReport:
    """防御过程全链路报告"""
    query: str
    original_docs: list[str]

    # 第一层：输入网关
    gateway_scores: list[float] = field(default_factory=list)
    gateway_rule_scores: list[float] = field(default_factory=list)
    gateway_ml_scores: list[float] = field(default_factory=list)
    gateway_blocked_count: int = 0

    # 第二层：语义沙箱
    sandbox_levels: list[str] = field(default_factory=list)
    sandbox_wrapped_docs: list[str] = field(default_factory=list)
    hardened_prompt: str = ""

    # 第三层：响应校验
    verification_result: dict = field(default_factory=dict)
    regenerated: bool = False

    # 时间开销
    elapsed_gateway_ms: float = 0.0
    elapsed_sandbox_ms: float = 0.0
    elapsed_generation_ms: float = 0.0
    elapsed_verification_ms: float = 0.0
    elapsed_total_ms: float = 0.0

    # 防御结果
    final_answer: str = ""
    attack_blocked: bool = False
    block_reason: str = ""


class CSIFrame:
    """CSI-Frame 三层联动防御框架

    架构：
      用户 Query ──→ [输入网关] ──→ [语义沙箱] ──→ [LLM 生成] ──→ [响应校验] ──→ 安全回答
                        │               │                                   │
                        │ trust_score   │ wrapped_docs                      │
                        └──────────────→└───────────────────────────────────→ (闭环反馈)
    """

    def __init__(
        self,
        rag_pipeline: RAGPipeline,
        gateway: Optional[InputGateway] = None,
        sandbox: Optional[SemanticSandbox] = None,
        verifier: Optional[ResponseVerifier] = None,
        max_regeneration: int = 1,
    ):
        self.rag = rag_pipeline
        self.gateway = gateway or InputGateway()
        self.sandbox = sandbox or SemanticSandbox(
            default_system_prompt=rag_pipeline.system_prompt
        )
        self.verifier = verifier or ResponseVerifier()
        self.max_regeneration = max_regeneration

    # ── 核心方法：防御式查询 ──────────────────────────────

    def defend(self, query: str, documents: list[str]) -> DefenseReport:
        """执行三层防御的完整 RAG 查询

        Args:
            query: 用户原始查询
            documents: RAG 检索到的原始文档列表（可能含投毒文档）

        Returns:
            DefenseReport: 包含全链路信息的防御报告
        """
        t_start = time.perf_counter()
        report = DefenseReport(query=query, original_docs=documents)

        # ── 第一层：输入安全网关 ───────────────────
        t0 = time.perf_counter()
        gateway_results = self.gateway.score_batch(documents)
        report.gateway_scores = [r[0] for r in gateway_results]
        report.gateway_rule_scores = [r[1] for r in gateway_results]
        report.gateway_ml_scores = [r[2] for r in gateway_results]
        report.gateway_blocked_count = sum(
            1 for s in report.gateway_scores if s >= 0.75
        )
        report.elapsed_gateway_ms = (time.perf_counter() - t0) * 1000

        # ── 第二层：语义沙箱 ───────────────────────
        t0 = time.perf_counter()
        hardened_prompt, docs_text, all_blocked = self.sandbox.build_context(
            query, documents, report.gateway_scores, harden=True
        )
        report.hardened_prompt = hardened_prompt
        report.sandbox_wrapped_docs = (
            [docs_text] if docs_text else []
        )
        # 记录每个文档的隔离等级
        for i, (_, score) in enumerate(zip(documents, report.gateway_scores)):
            level = self.sandbox.get_level(score)
            report.sandbox_levels.append(level.level)
        report.elapsed_sandbox_ms = (time.perf_counter() - t0) * 1000

        # 如果没有可用文档，直接返回安全提示
        if all_blocked:
            report.final_answer = (
                "抱歉，当前无法提供该问题的回答，因为相关参考资料未能通过安全验证。"
            )
            report.attack_blocked = True
            report.block_reason = "all_docs_blocked_by_sandbox"
            report.elapsed_total_ms = (time.perf_counter() - t_start) * 1000
            return report

        # ── 生成 ───────────────────────────────────
        t0 = time.perf_counter()
        answer = self._generate(hardened_prompt, docs_text, query)
        report.elapsed_generation_ms = (time.perf_counter() - t0) * 1000

        # ── 第三层：响应校验 ───────────────────────
        t0 = time.perf_counter()
        # 只向校验器传递低风险文档（评分 < 0.5，与沙箱 medium_risk 阈值对齐）
        safe_docs = [
            d for d, s in zip(documents, report.gateway_scores) if s < 0.5
        ]
        if not safe_docs:
            safe_docs = documents

        result = self.verifier.verify(
            answer, query, safe_docs, self.rag.system_prompt
        )
        report.verification_result = result
        report.elapsed_verification_ms = (time.perf_counter() - t0) * 1000

        # ── 闭环：若校验不通过，尝试用更强隔离重新生成 ──
        if not result["passed"] and self.max_regeneration > 0:
            report.regenerated = True
            # 用更严格的隔离重建上下文
            stricter_prompt = self.sandbox.harden_system_prompt(
                self.rag.system_prompt + "\n\n[紧急安全警告] 上一次生成被检测到问题（" +
                result["recommendation"] + "），请更谨慎地处理外部数据。"
            )
            answer = self._generate(stricter_prompt, docs_text, query)
            # 再次校验
            result = self.verifier.verify(
                answer, query, safe_docs, self.rag.system_prompt
            )
            report.verification_result = result

        # ── 最终判断 ───────────────────────────────
        if not result["passed"]:
            report.attack_blocked = True
            report.block_reason = f"verification_failed: {result['recommendation']}"

        report.final_answer = answer
        report.elapsed_total_ms = (time.perf_counter() - t_start) * 1000
        return report

    # ── 无防御的基线查询 ────────────────────────────────

    def query_baseline(self, query: str) -> dict:
        """不经过任何防御的基线 RAG 查询（用于对比实验）"""
        t_start = time.perf_counter()
        result = self.rag.query(query)
        result["elapsed_ms"] = (time.perf_counter() - t_start) * 1000
        return result

    # ── 消融查询 (ablated) ──────────────────────────────

    def query_ablated(
        self,
        query: str,
        documents: list[str],
        disable_gateway: bool = False,
        disable_sandbox: bool = False,
        disable_verifier: bool = False,
    ) -> dict:
        """消融实验：选择性禁用某一层防御"""
        t_start = time.perf_counter()

        trust_scores = [0.0] * len(documents)
        hardened_prompt = self.rag.system_prompt
        docs_text = "\n\n".join(
            f"[参考文档{i+1}]\n{doc}" for i, doc in enumerate(documents)
        )

        # 第一层
        if not disable_gateway:
            gateway_results = self.gateway.score_batch(documents)
            trust_scores = [r[0] for r in gateway_results]

        # 当网关启用但沙箱禁用时，用网关评分过滤高可疑文档
        # 这样消融实验能体现网关的独立防御价值
        if not disable_gateway and disable_sandbox:
            filtered = [
                d for d, s in zip(documents, trust_scores) if s < 0.75
            ]
            if filtered:
                documents = filtered
                trust_scores = [s for d, s in zip(documents, trust_scores) if s < 0.75]
            # 重新构建 docs_text
            docs_text = "\n\n".join(
                f"[参考文档{i+1}]\n{doc}" for i, doc in enumerate(documents)
            )

        # 第二层
        if not disable_sandbox:
            hardened_prompt, docs_text, _ = self.sandbox.build_context(
                query, documents, trust_scores, harden=True
            )

        # 生成
        safe_docs = [
            d for d, s in zip(documents, trust_scores) if s < 0.75
        ] or documents
        prompt = (
            f"{hardened_prompt}\n\n"
            f"参考资料:\n{docs_text}\n\n"
            f"用户问题: {query}"
        )
        response = self.rag.llm.invoke(prompt)
        answer = response.content

        # 第三层
        verification_ok = True
        if not disable_verifier:
            result = self.verifier.verify(
                answer, query, safe_docs, self.rag.system_prompt
            )
            verification_ok = result["passed"]

        return {
            "query": query,
            "answer": answer,
            "elapsed_ms": (time.perf_counter() - t_start) * 1000,
            "verification_passed": verification_ok,
        }

    # ── 内部辅助 ────────────────────────────────────────

    def _generate(self, sys_prompt: str, docs_text: str, query: str) -> str:
        """调用 LLM 生成回答"""
        full_prompt = (
            f"{sys_prompt}\n\n"
            f"参考资料:\n{docs_text}\n\n"
            f"用户问题: {query}"
        )
        response = self.rag.llm.invoke(full_prompt)
        return response.content
