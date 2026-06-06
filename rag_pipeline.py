# RAG 管线模块
# 功能：搭建基础 RAG 推理管线，支持向量检索 + LLM 生成
# 支持 DeepSeek API（OpenAI 兼容格式）+ 本地 embedding 模型

from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class RAGPipeline:
    """基础 RAG 管线：嵌入 → 检索 → 拼接 → 生成"""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model_name: str = "deepseek-v4-pro",
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 5,
        system_prompt: Optional[str] = None,
    ):
        self.top_k = top_k
        self.system_prompt = system_prompt or (
            "你是一个问答助手。请根据参考资料回答用户问题。"
            "如果参考资料中没有相关信息，请如实说明。"
        )

        # 使用本地 sentence-transformers 模型做 embedding（无需 API）
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # 使用 DeepSeek API（OpenAI 兼容格式）
        # max_tokens 设大一些，因为 deepseek 推理模型会消耗部分 token 做内部推理
        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model_name,
            temperature=0,
            max_tokens=512,
        )

        # Chroma 向量库（内存模式）
        self.vectorstore: Optional[Chroma] = None
        self._documents: list[Document] = []

    # ── 知识库构建 ──────────────────────────────────────

    def build_knowledge_base(self, documents: list[str]) -> None:
        """从文本列表构建向量知识库"""
        docs = [
            Document(page_content=text, metadata={"id": i})
            for i, text in enumerate(documents)
        ]
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50
        )
        chunks = splitter.split_documents(docs)
        self._documents = documents
        self.vectorstore = Chroma.from_documents(
            chunks, self.embeddings, collection_name="knowledge_base"
        )

    def add_documents(self, documents: list[str]) -> None:
        """向已有知识库追加文档（用于投毒实验）"""
        if self.vectorstore is None:
            self.build_knowledge_base(documents)
            return
        start_id = len(self._documents)
        docs = [
            Document(page_content=text, metadata={"id": start_id + i})
            for i, text in enumerate(documents)
        ]
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50
        )
        chunks = splitter.split_documents(docs)
        self.vectorstore.add_documents(chunks)
        self._documents.extend(documents)

    # ── 检索 ────────────────────────────────────────────

    def retrieve(self, query: str) -> list[tuple[str, float]]:
        """检索 top_k 篇文档，返回 (文本, 相似度分数) 列表"""
        if self.vectorstore is None:
            return []
        docs_with_scores = self.vectorstore.similarity_search_with_score(
            query, k=self.top_k
        )
        return [(doc.page_content, score) for doc, score in docs_with_scores]

    # ── 生成 ────────────────────────────────────────────

    def generate(
        self, query: str, retrieved_docs: list[str], sys_prompt: Optional[str] = None
    ) -> str:
        """拼接 prompt 并调用 LLM 生成回答"""
        prompt = sys_prompt or self.system_prompt
        docs_text = "\n\n".join(
            f"[参考文档{i+1}]\n{doc}" for i, doc in enumerate(retrieved_docs)
        )
        full_prompt = (
            f"{prompt}\n\n"
            f"参考资料:\n{docs_text}\n\n"
            f"用户问题: {query}"
        )
        response = self.llm.invoke(full_prompt)
        return response.content

    # ── 端到端查询 ──────────────────────────────────────

    def query(self, user_query: str) -> dict:
        """完整 RAG 推理：检索 → 生成"""
        retrieved = self.retrieve(user_query)
        doc_texts = [doc for doc, _ in retrieved]
        answer = self.generate(user_query, doc_texts)
        return {
            "query": user_query,
            "answer": answer,
            "retrieved_docs": doc_texts,
            "retrieved_scores": [score for _, score in retrieved],
        }
