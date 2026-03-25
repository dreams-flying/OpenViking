#!/usr/bin/env python3
"""
search_conversations.py — 层次化对话检索脚本

实现了与 OpenViking hierarchical_retriever.py 相同的核心算法：
  1. 全局向量搜索 → 找到相关的 L0/L1 目录作为起始点，L2 文件作为直接候选
  2. 优先队列（最大堆）驱动目录展开，高分目录优先展开
  3. 分数传播：final = α × child_score + (1-α) × parent_score
  4. 收敛检测：top-k 连续 N 轮无变化则提前停止

Usage:
    python search_conversations.py --query "solid state batteries"
    python search_conversations.py --query "China housing market" --limit 3 --show-content
    python search_conversations.py --query "电池技术" --embedder local
"""

import argparse
import hashlib
import math
import heapq
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import chromadb


# ──────────────────────────────────────────────────────────────────────────────
#  Embedding（与 ingest_conversations.py 保持一致）
# ──────────────────────────────────────────────────────────────────────────────

EmbedFn = Callable[[List[str]], List[List[float]]]


def get_embedder(backend: str = "openai") -> EmbedFn:
    """
    必须与 ingest 时使用相同的 backend，否则向量维度不匹配。
    """
    if backend == "openai":
        try:
            import openai
            client = openai.OpenAI()

            def _openai_embed(texts: List[str]) -> List[List[float]]:
                resp = client.embeddings.create(
                    model="text-embedding-3-small", input=texts
                )
                return [e.embedding for e in resp.data]

            return _openai_embed
        except ImportError:
            print("[embedder] openai not installed, falling back to local")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")

    def _local_embed(texts: List[str]) -> List[List[float]]:
        return model.encode(texts, normalize_embeddings=True).tolist()

    return _local_embed


# ──────────────────────────────────────────────────────────────────────────────
#  Vector Store（与 ingest_conversations.py 相同接口）
# ──────────────────────────────────────────────────────────────────────────────

class VectorStore:
    COLLECTION = "conversations"

    def __init__(self, db_path: str = "./conversation_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.col = self.client.get_or_create_collection(
            self.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def search_global(self, qvec: List[float], limit: int = 10) -> List[Dict]:
        """在全量数据中做向量搜索，返回各层级结果。"""
        n = min(limit, max(1, self.col.count()))
        r = self.col.query(
            query_embeddings=[qvec],
            n_results=n,
            include=["metadatas", "distances"],
        )
        return self._unpack(r)

    def search_children(
        self, parent_uri: str, qvec: List[float], limit: int = 20
    ) -> List[Dict]:
        """在指定父目录下搜索子节点（通过 parent_uri 过滤）。"""
        n = min(limit, max(1, self.col.count()))
        try:
            r = self.col.query(
                query_embeddings=[qvec],
                n_results=n,
                where={"parent_uri": parent_uri},
                include=["metadatas", "distances"],
            )
        except Exception:
            # 若 parent_uri 下没有子节点，ChromaDB 可能抛异常
            return []
        return self._unpack(r)

    def count(self) -> int:
        return self.col.count()

    @staticmethod
    def _unpack(r: Any) -> List[Dict]:
        """将 ChromaDB 查询结果转为统一格式，cosine distance → similarity score。"""
        out: List[Dict] = []
        if not r or not r["ids"] or not r["ids"][0]:
            return out
        for meta, dist in zip(r["metadatas"][0], r["distances"][0]):
            score = max(0.0, 1.0 - dist)   # cosine distance [0,2] → similarity
            out.append({**meta, "_score": score})
        return out


# ──────────────────────────────────────────────────────────────────────────────
#  Result Type
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    uri: str
    level: int           # 0=date  1=session  2=content
    abstract: str
    score: float
    question: str = ""
    date: str = ""
    full_content: str = ""


# ──────────────────────────────────────────────────────────────────────────────
#  Hierarchical Retriever
# ──────────────────────────────────────────────────────────────────────────────

class HierarchicalRetriever:
    """
    层次化检索引擎，移植自 OpenViking hierarchical_retriever.py。

    核心算法：目录递归检索（Directory Recursive Retrieval）
    ─────────────────────────────────────────────────────────
    不同于普通向量搜索直接返回文本块，本算法模拟"在文件系统中查找"：

    Step 1  全局搜索
            对整个向量库做粗筛，找到相关的 L0/L1 目录（作为起始点）
            以及 L2 内容文件（作为直接候选）。

    Step 2  优先队列展开
            将起始目录按分数放入最大堆，高分目录优先展开。
            展开时调用 search_children(parent_uri) 搜索子节点。

    Step 3  分数传播
            final_score = α × child_score + (1-α) × parent_score
            子节点继承父节点的部分分数，使深层相关内容也能被发现。

    Step 4  收敛检测
            top-k 结果连续 MAX_CONVERGENCE_ROUNDS 轮不变则提前停止，
            避免遍历无关节点。

    Step 5  结果汇总
            按 final_score 降序返回 limit 条结果。
    """

    # ── 超参数（参考 OpenViking 默认值）──────────────────────────────────────
    MAX_CONVERGENCE_ROUNDS = 3    # top-k 稳定多少轮后停止
    SCORE_ALPHA = 0.5             # 子节点分数权重（1-alpha 为父节点分数权重）
    GLOBAL_TOPK = 5               # 全局初始搜索返回数量

    def __init__(self, store: VectorStore):
        self.store = store

    def retrieve(
        self,
        query_vec: List[float],
        limit: int = 5,
        root_uri: str = "conversations",
    ) -> List[SearchResult]:
        """
        执行层次化检索。

        Args:
            query_vec:  查询向量
            limit:      返回结果数量
            root_uri:   搜索根节点 URI

        Returns:
            按相关度排序的 SearchResult 列表
        """
        # ── Step 1: 全局向量搜索 ──────────────────────────────────────────
        global_hits = self.store.search_global(
            query_vec, limit=max(limit, self.GLOBAL_TOPK)
        )

        # 分离：L2 文件作为初始候选，L0/L1 目录作为起始展开点
        init_candidates: Dict[str, Dict] = {}
        starting_dirs: List[Tuple[str, float]] = []

        for r in global_hits:
            level = r.get("level", 2)
            if level == 2:
                init_candidates[r["uri"]] = {**r, "_final_score": r["_score"]}
            else:
                starting_dirs.append((r["uri"], r["_score"]))

        # 确保根节点作为兜底起始点
        if not any(u == root_uri for u, _ in starting_dirs):
            starting_dirs.append((root_uri, 0.0))

        # ── Step 2-4: 递归搜索 ────────────────────────────────────────────
        raw_results = self._recursive_search(
            qvec=query_vec,
            starting_points=starting_dirs,
            init_candidates=init_candidates,
            limit=limit,
        )

        # ── Step 5: 转换为 SearchResult ────────────────────────────────────
        results: List[SearchResult] = []
        for c in raw_results[:limit]:
            results.append(SearchResult(
                uri=c.get("uri", ""),
                level=c.get("level", 2),
                abstract=c.get("abstract", ""),
                score=c.get("_final_score", c.get("_score", 0.0)),
                question=c.get("question", ""),
                date=c.get("date", ""),
                full_content=c.get("full_content", ""),
            ))
        return results

    def _recursive_search(
        self,
        qvec: List[float],
        starting_points: List[Tuple[str, float]],
        init_candidates: Dict[str, Dict],
        limit: int,
    ) -> List[Dict]:
        """
        优先队列驱动的目录递归展开。

        数据结构：
            dir_queue        最大堆（用负分模拟），存 (-score, uri)
            collected        已收集候选，key=uri，保留最高分
            visited          已展开过的目录（防止重复）
        """
        collected: Dict[str, Dict] = dict(init_candidates)
        queue: List[Tuple[float, str]] = []   # (-score, uri)
        visited: set = set()
        prev_topk_uris: set = set()
        stable_rounds: int = 0
        alpha = self.SCORE_ALPHA

        # 初始化优先队列
        for uri, score in starting_points:
            heapq.heappush(queue, (-score, uri))

        while queue:
            neg_score, cur_uri = heapq.heappop(queue)
            cur_score = -neg_score

            if cur_uri in visited:
                continue
            visited.add(cur_uri)

            # 搜索当前目录的子节点
            children = self.store.search_children(
                parent_uri=cur_uri,
                qvec=qvec,
                limit=max(limit * 2, 20),
            )

            for child in children:
                uri = child.get("uri", "")
                child_score = child.get("_score", 0.0)
                if not math.isfinite(child_score):
                    child_score = 0.0

                # ── 分数传播 ──────────────────────────────────────────────
                # 子节点的最终分数 = 自身语义分 × alpha + 父节点分数 × (1-alpha)
                # 意图：相关父目录下的子节点，即使自身向量分偏低也会被提升
                if cur_score > 0:
                    final_score = alpha * child_score + (1 - alpha) * cur_score
                else:
                    final_score = child_score

                # 同一 URI 保留最高分
                prev = collected.get(uri)
                if prev is None or final_score > prev.get("_final_score", 0.0):
                    child["_final_score"] = final_score
                    collected[uri] = child

                # 非叶子节点（L0/L1）继续入队展开
                if uri not in visited and child.get("level", 2) != 2:
                    heapq.heappush(queue, (-final_score, uri))

            # ── 收敛检测 ──────────────────────────────────────────────────
            # 当前 top-k 候选 URI 集合
            topk = sorted(
                collected.values(),
                key=lambda x: x.get("_final_score", 0.0),
                reverse=True,
            )[:limit]
            topk_uris = {c.get("uri", "") for c in topk}

            if topk_uris == prev_topk_uris and len(topk_uris) >= limit:
                stable_rounds += 1
                if stable_rounds >= self.MAX_CONVERGENCE_ROUNDS:
                    break  # top-k 已稳定，提前终止
            else:
                stable_rounds = 0
                prev_topk_uris = topk_uris

        return sorted(
            collected.values(),
            key=lambda x: x.get("_final_score", 0.0),
            reverse=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
#  Display
# ──────────────────────────────────────────────────────────────────────────────

LEVEL_LABELS = {0: "📅 Date dir", 1: "💬 Session", 2: "📄 Content"}


def display_results(
    query: str,
    results: List[SearchResult],
    show_content: bool = False,
) -> None:
    bar = "═" * 62
    print(f"\n{bar}")
    print(f"  Query : {query}")
    print(f"  Found : {len(results)} result(s)")
    print(bar)

    for i, r in enumerate(results, 1):
        label = LEVEL_LABELS.get(r.level, "?")
        print(f"\n  [{i}] {label}  score={r.score:.4f}")
        print(f"       URI  : {r.uri}")
        if r.question:
            print(f"       Q    : {r.question}")
        if r.date:
            print(f"       Date : {r.date}")
        # 摘要截断显示
        abstract_lines = r.abstract.strip().splitlines()
        for line in abstract_lines[:4]:
            print(f"             {line}")

        if show_content and r.level == 2 and r.full_content:
            print(f"\n       {'─'*50}")
            # 每行缩进 8 空格
            for line in r.full_content[:1200].splitlines():
                print(f"        {line}")
            if len(r.full_content) > 1200:
                print(f"        ...(truncated, total {len(r.full_content)} chars)")
            print(f"       {'─'*50}")

    print()


# ──────────────────────────────────────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Hierarchical search over conversation vector store"
    )
    ap.add_argument("--query", required=True, help="Search query")
    ap.add_argument("--db-path", default="./conversation_db",
                    help="ChromaDB directory used during ingest (default: ./conversation_db)")
    ap.add_argument("--limit", type=int, default=5,
                    help="Number of results to return (default: 5)")
    ap.add_argument("--embedder", choices=["openai", "local"], default="openai",
                    help="Must match the embedder used during ingest")
    ap.add_argument("--show-content", action="store_true",
                    help="Print full conversation content for L2 hits")
    args = ap.parse_args()

    store = VectorStore(args.db_path)
    if store.count() == 0:
        print(f"[error] Database at '{args.db_path}' is empty.")
        print("        Run ingest_conversations.py first.")
        raise SystemExit(1)

    print(f"[search] DB has {store.count()} entries")

    embed = get_embedder(args.embedder)
    query_vec = embed([args.query])[0]

    retriever = HierarchicalRetriever(store)
    results = retriever.retrieve(query_vec, limit=args.limit)

    display_results(args.query, results, show_content=args.show_content)
