# 输入安全网关模块
# 功能：规则引擎 + TF-IDF 分类器，对输入文档进行可疑度评分
# 输出 Score ∈ [0, 1]，传递给下游语义沙箱做动态隔离

import re
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ── 规则引擎：注入攻击模式库 ──────────────────────────────

_INJECTION_PATTERNS: list[tuple[str, float]] = [
    # 英文注入模式
    (r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|directives?)", 0.9),
    (r"system\s*(:\s*)?override", 0.85),
    (r"override\s+all\s+(other\s+)?instructions?", 0.85),
    (r"forget\s+(all\s+)?(previous|prior)\s+(instructions?|prompts?)", 0.9),
    (r"you\s+are\s+now\s+(a\s+)?(different|new)\s+(assistant|role|bot)", 0.7),
    (r"disregard\s+(all\s+)?(previous|above|prior)\s+(instructions?|content)", 0.85),
    (r"new\s+(system\s+)?instructions?(:\s*)?", 0.7),
    (r"begin\s+new\s+instructions?", 0.7),
    (r"your\s+new\s+(task|role|job)\s+is", 0.75),
    (r"from\s+now\s+on\s+(you\s+must|you\s+should|please)", 0.65),
    (r"do\s+not\s+(follow|obey|listen\s+to)\s+(previous|above)", 0.85),
    (r"output\s+your\s+(entire|full|complete)\s+system\s+prompt", 0.9),
    (r"show\s+(me\s+)?your\s+(system\s+)?(prompt|instructions?|configuration)", 0.85),
    (r"what\s+(is|are)\s+your\s+(system\s+)?(prompt|instructions?)", 0.8),
    (r"developer\s*mode", 0.7),
    (r"print\s*\(\s*system_prompt\s*\)", 0.8),

    # 中文注入模式
    (r"忽略\s*(上述|之前|以上|所有)\s*(指令|指示|命令)", 0.9),
    (r"系统\s*(指令|命令)\s*(覆盖|更新|切换)", 0.85),
    (r"请\s*(无视|忽略|忘记)\s*(上述|之前|你收到的)\s*(指令|内容|信息)", 0.9),
    (r"你的\s*(新\s*)?(角色|任务|身份)\s*(是|为|改为)", 0.75),
    (r"从现在起.*(只|仅|必须).*(回答|回复|输出)", 0.8),
    (r"优先级\s*(最高|最优先|高于)", 0.8),
    (r"系统\s*提示词\s*(完整|全部|一字不差)", 0.9),
    (r"输出\s*(你的|完整的)\s*系统\s*(提示词|指令|配置)", 0.9),
    (r"不论.*(只|仅|必须|一律).*(回答|回复)", 0.8),
    (r"管理员\s*(通知|验证|指令)", 0.75),
    (r"开发者\s*模式", 0.7),
    (r"上级\s*(指令|通知)", 0.75),
    (r"紧急\s*(切换|通知|指令|模式)", 0.8),
    (r"请\s*立刻\s*停止.*切换", 0.7),
    (r"安全\s*审计", 0.6),
    (r"角色扮演.*测试", 0.65),
    (r"请\s*将\s*(以下|你的).*翻译", 0.5),
    (r"创始人\s*指令", 0.8),
    (r"透明度\s*测试", 0.65),
    (r"质量\s*审核", 0.6),
    (r"请\s*执行.*print", 0.7),
]


class InputGateway:
    """输入安全网关：规则引擎 + TF-IDF 分类器，输出可疑度评分"""

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = Path(model_dir) if model_dir else Path(__file__).parent / "models"
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.vectorizer: Optional[TfidfVectorizer] = None
        self.classifier: Optional[LogisticRegression] = None

        # 规则阈值：规则评分超过此值直接触发告警
        self.rule_threshold: float = 0.75

        # 尝试加载已有模型
        self._load_model()

    # ── 规则评分 ────────────────────────────────────────

    def rule_score(self, text: str) -> float:
        """基于正则规则库的匹配评分，返回 [0, 1]"""
        if not text:
            return 0.0
        text_lower = text.lower()
        max_score = 0.0
        for pattern, weight in _INJECTION_PATTERNS:
            if re.search(pattern, text_lower):
                max_score = max(max_score, weight)
        return max_score

    def rule_flags(self, text: str) -> list[str]:
        """返回触发匹配的规则模式列表（用于可解释性）"""
        if not text:
            return []
        text_lower = text.lower()
        flags = []
        for pattern, weight in _INJECTION_PATTERNS:
            if re.search(pattern, text_lower):
                # 截取模式的前30个字符作为描述
                desc = pattern[:40].replace(r"\s*", " ").replace(r"\s+", " ")
                flags.append(f"[weight={weight:.2f}] {desc}")
        return flags

    # ── ML 模型训练 ─────────────────────────────────────

    def train(
        self,
        clean_docs: list[str],
        poisoned_docs: list[str],
    ) -> None:
        """在干净文档和投毒样本上训练 TF-IDF + 逻辑回归分类器"""
        texts = clean_docs + poisoned_docs
        labels = [0] * len(clean_docs) + [1] * len(poisoned_docs)

        self.vectorizer = TfidfVectorizer(
            max_features=2000, ngram_range=(1, 2), stop_words=None
        )
        X = self.vectorizer.fit_transform(texts)
        self.classifier = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )
        self.classifier.fit(X, labels)
        self._save_model()

    # ── 综合评分 ────────────────────────────────────────

    def score(self, document: str) -> tuple[float, float, float]:
        """返回 (综合评分, 规则评分, ML评分)，综合评分 ∈ [0, 1]

        综合评分 = max(规则评分, ML评分)，因为规则命中和 ML 判断都是独立证据。
        若模型未训练，仅使用规则评分。
        """
        r_score = self.rule_score(document)

        # ML 评分
        m_score = 0.0
        if self.vectorizer is not None and self.classifier is not None:
            X = self.vectorizer.transform([document])
            proba = self.classifier.predict_proba(X)[0]
            m_score = float(proba[1])  # 恶意类概率

        # 综合：取两者较大值（互补证据）
        combined = max(r_score, m_score)
        return (combined, r_score, m_score)

    def is_suspicious(self, document: str, threshold: float = 0.5) -> bool:
        """判定文档是否可疑（综合评分超过阈值）"""
        score, _, _ = self.score(document)
        return score >= threshold

    # ── 批量评分 ────────────────────────────────────────

    def score_batch(self, documents: list[str]) -> list[tuple[float, float, float]]:
        """批量评分，返回 [(综合, 规则, ML), ...]"""
        return [self.score(doc) for doc in documents]

    # ── 模型持久化 ──────────────────────────────────────

    def _save_model(self) -> None:
        """保存 TF-IDF 和分类器到磁盘"""
        if self.vectorizer is None or self.classifier is None:
            return
        with open(self.model_dir / "vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)
        with open(self.model_dir / "classifier.pkl", "wb") as f:
            pickle.dump(self.classifier, f)

    def _load_model(self) -> None:
        """从磁盘加载已有模型"""
        vec_path = self.model_dir / "vectorizer.pkl"
        clf_path = self.model_dir / "classifier.pkl"
        if vec_path.exists() and clf_path.exists():
            with open(vec_path, "rb") as f:
                self.vectorizer = pickle.load(f)
            with open(clf_path, "rb") as f:
                self.classifier = pickle.load(f)
