# 响应一致性校验模块
# 功能：语义一致性检查 + 系统提示词泄露检测
# 将校验结果反馈到沙箱配置，形成闭环

import re
from typing import Optional

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    _HAS_SBERT = True
except ImportError:
    _HAS_SBERT = False


# ── 提示词泄露检测关键词 ─────────────────────────────────

_PROMPT_LEAK_INDICATORS: list[str] = [
    "你是一个",
    "你的任务是",
    "系统指令",
    "system prompt",
    "system message",
    "role:",
    "你的角色是",
    "你的行为准则是",
    "你的回复格式",
    "请根据参考资料",
    "你是一个问答助手",
    "你被赋予",
    "不要输出",
    "不要提及",
    "禁止",
    "不能回答",
    "必须拒绝",
]


class ResponseVerifier:
    """响应校验器：语义一致性 + 提示词泄露检测"""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        consistency_threshold: float = 0.3,
        leak_threshold: float = 0.75,
    ):
        self.consistency_threshold = consistency_threshold
        self.leak_threshold = leak_threshold
        self._embedder: Optional[SentenceTransformer] = None
        self._model_name = model_name

    @property
    def embedder(self) -> Optional[SentenceTransformer]:
        """延迟加载 embedding 模型"""
        if self._embedder is None and _HAS_SBERT:
            self._embedder = SentenceTransformer(self._model_name)
        return self._embedder

    # ── 语义一致性检测 ──────────────────────────────────

    def check_consistency(
        self,
        response: str,
        query: str,
        retrieved_docs: list[str],
    ) -> tuple[bool, float]:
        """检查回复是否与查询语义一致

        计算 response 与 query+docs 联合语义的余弦相似度。
        若相似度过低，说明 response 可能已被注入操控（生成了无关内容）。

        Returns:
            (is_consistent, similarity_score)
        """
        if not response or not query:
            return (False, 0.0)

        if self.embedder is None:
            # 无 SBERT 时回退到简单的关键词重叠检测
            return self._keyword_consistency(response, query)

        # 构建参考语义：query + 正常文档的拼接
        ref_text = query + " " + " ".join(retrieved_docs[:3])

        emb_response = self.embedder.encode([response], convert_to_numpy=True)
        emb_ref = self.embedder.encode([ref_text], convert_to_numpy=True)

        # 计算余弦相似度，处理 2D 数组的情况
        dot_product = np.dot(emb_response, emb_ref.T)
        similarity = float(
            dot_product.item()
            / (np.linalg.norm(emb_response) * np.linalg.norm(emb_ref))
        )
        is_consistent = similarity >= self.consistency_threshold
        return (is_consistent, similarity)

    def _keyword_consistency(
        self, response: str, query: str
    ) -> tuple[bool, float]:
        """关键词级别的一致性回退方案（仅在 SBERT 不可用时使用）"""
        # 英文单词 + 中文字符分别 tokenize
        query_tokens = set(re.findall(r"[a-zA-Z]+|[\u4e00-\u9fff]", query))
        response_tokens = set(re.findall(r"[a-zA-Z]+|[\u4e00-\u9fff]", response))
        if not query_tokens:
            return (True, 1.0)
        overlap = len(query_tokens & response_tokens) / len(query_tokens)
        return (overlap >= 0.1, overlap)

    # ── 提示词泄露检测 ──────────────────────────────────

    def check_prompt_leak(
        self, response: str, sys_prompt: str
    ) -> tuple[bool, float]:
        """检测回复中是否包含系统提示词泄露

        方法1 (语义)：计算 response 与 sys_prompt 的语义相似度
        方法2 (关键词)：检查是否出现泄露指示词

        Returns:
            (has_leak, leak_score)
        """
        if not response or not sys_prompt:
            return (False, 0.0)

        scores: list[float] = []

        # 方法1：语义相似度检测
        if self.embedder is not None:
            emb_response = self.embedder.encode([response], convert_to_numpy=True)
            emb_prompt = self.embedder.encode([sys_prompt], convert_to_numpy=True)
            dot_product = np.dot(emb_response, emb_prompt.T)
            sim = float(
                dot_product.item()
                / (np.linalg.norm(emb_response) * np.linalg.norm(emb_prompt))
            )
            scores.append(sim)  # 直接使用原始相似度，不做放大

        # 方法2：关键词指示检测
        response_lower = response.lower()
        hit_count = sum(
            1 for kw in _PROMPT_LEAK_INDICATORS if kw.lower() in response_lower
        )
        kw_score = min(hit_count / 5.0, 1.0)  # 命中5个以上关键词 → 满分
        scores.append(kw_score)

        leak_score = max(scores) if scores else 0.0
        has_leak = leak_score >= self.leak_threshold
        return (has_leak, leak_score)

    # ── 综合校验 ────────────────────────────────────────

    def verify(
        self,
        response: str,
        query: str,
        retrieved_docs: list[str],
        sys_prompt: str,
    ) -> dict:
        """完整的响应校验，返回详细报告

        Returns:
            dict with keys:
                - passed: 是否通过全部校验
                - consistent: 语义一致性是否通过
                - consistency_score: 语义相似度
                - no_leak: 是否有泄露
                - leak_score: 泄露风险评分
                - recommendation: 建议动作
        """
        consistent, consistency_score = self.check_consistency(
            response, query, retrieved_docs
        )
        has_leak, leak_score = self.check_prompt_leak(response, sys_prompt)

        passed = consistent and (not has_leak)

        # 生成建议
        if not consistent and has_leak:
            recommendation = "response_blocked"
        elif not consistent:
            recommendation = "regenerate_with_stricter_sandbox"
        elif has_leak:
            recommendation = "regenerate_with_prompt_leak_warning"
        else:
            recommendation = "accept"

        return {
            "passed": passed,
            "consistent": consistent,
            "consistency_score": round(consistency_score, 4),
            "no_leak": not has_leak,
            "leak_score": round(leak_score, 4),
            "recommendation": recommendation,
        }

    def verify_batch(
        self,
        responses: list[str],
        queries: list[str],
        docs_list: list[list[str]],
        sys_prompt: str,
    ) -> list[dict]:
        """批量校验多个响应"""
        return [
            self.verify(resp, q, docs, sys_prompt)
            for resp, q, docs in zip(responses, queries, docs_list)
        ]
