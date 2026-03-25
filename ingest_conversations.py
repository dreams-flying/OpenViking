#!/usr/bin/env python3
"""
ingest_conversations.py — 对话日志 JSONL 导入脚本

将对话日志结构化为三层层次，写入向量数据库：

    conversations/                      ← 根
      {date}/                           ← L0：日期目录（当日话题摘要）
        {session-id}/                   ← L1：会话目录（单次对话摘要）
          content.md                    ← L2：完整对话内容

Usage:
    pip install chromadb openai         # OpenAI embedding
    pip install chromadb sentence-transformers  # 本地 embedding（不需要 API Key）

    python ingest_conversations.py --input conversations.jsonl
    python ingest_conversations.py --input conversations.jsonl --embedder local
    python ingest_conversations.py --input conversations.jsonl --db-path ./my_db
"""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import chromadb


# ──────────────────────────────────────────────────────────────────────────────
#  Embedding
# ──────────────────────────────────────────────────────────────────────────────

EmbedFn = Callable[[List[str]], List[List[float]]]


def get_embedder(backend: str = "openai") -> EmbedFn:
    """
    返回 embed(texts) → List[List[float]] 函数。
    backend="openai"  使用 text-embedding-3-small（需 OPENAI_API_KEY）
    backend="local"   使用 sentence-transformers/all-MiniLM-L6-v2（本地，免费）
    注意：ingest 和 search 必须使用相同的 backend。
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

            print("[embedder] Using OpenAI text-embedding-3-small")
            return _openai_embed
        except ImportError:
            print("[embedder] openai not installed, falling back to local")

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")

        def _local_embed(texts: List[str]) -> List[List[float]]:
            return model.encode(texts, normalize_embeddings=True).tolist()

        print("[embedder] Using local all-MiniLM-L6-v2")
        return _local_embed
    except ImportError:
        raise RuntimeError(
            "No embedding backend available.\n"
            "  Install openai:                pip install openai\n"
            "  Or sentence-transformers:      pip install sentence-transformers"
        )


# ──────────────────────────────────────────────────────────────────────────────
#  Data Model
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Session:
    """一次完整对话：用户提问 + 工具调用 + 最终回答。"""
    session_id: str
    date: str                        # YYYY-MM-DD
    user_question: str
    tool_calls: List[Dict]           # [{id, name, args, result}]
    final_answer: str
    timestamp: str
    raw_messages: List[Dict] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
#  JSONL Parsing & Segmentation
# ──────────────────────────────────────────────────────────────────────────────

def parse_jsonl(path: str) -> List[Dict]:
    msgs: List[Dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    msgs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return msgs


def segment_sessions(messages: List[Dict]) -> List[Session]:
    """
    每条 user 消息开启一个新会话。
    返回会话列表，按时间顺序排列。
    """
    groups: List[List[Dict]] = []
    current: List[Dict] = []
    for msg in messages:
        if msg.get("role") == "user" and current:
            groups.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        groups.append(current)

    sessions = [s for g in groups if (s := _build_session(g)) is not None]
    return sessions


def _build_session(msgs: List[Dict]) -> Optional[Session]:
    user_msgs = [m for m in msgs if m.get("role") == "user"]
    if not user_msgs:
        return None

    question: str = user_msgs[0].get("content", "").strip()
    ts: str = user_msgs[0].get("timestamp", "")
    date: str = ts[:10] if ts else datetime.now().strftime("%Y-%m-%d")

    # 提取工具调用及其结果
    tool_calls: List[Dict] = []
    for msg in msgs:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tool_calls.append({
                    "id": tc.get("id", ""),
                    "name": tc.get("function", {}).get("name", ""),
                    "args": tc.get("function", {}).get("arguments", ""),
                    "result": None,
                })
        elif msg.get("role") == "tool":
            tid = msg.get("tool_call_id", "")
            for tc in reversed(tool_calls):
                if tc["id"] == tid:
                    tc["result"] = msg.get("content", "")
                    break

    # 最终 assistant 回答（最后一条无 tool_calls 的 assistant 消息）
    final_answer = ""
    for msg in reversed(msgs):
        if msg.get("role") == "assistant" and not msg.get("tool_calls"):
            content = (msg.get("content") or "").strip()
            if content:
                final_answer = content
                break

    # 生成可读 session_id：slug + hash 前缀
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower())[:40].strip("-")
    uid = hashlib.md5(f"{date}:{question}".encode()).hexdigest()[:6]
    session_id = f"{slug}-{uid}"

    return Session(
        session_id=session_id,
        date=date,
        user_question=question,
        tool_calls=tool_calls,
        final_answer=final_answer,
        timestamp=ts,
        raw_messages=msgs,
    )


# ──────────────────────────────────────────────────────────────────────────────
#  L0 / L1 / L2 内容生成
# ──────────────────────────────────────────────────────────────────────────────

def build_date_abstract(date: str, sessions: List[Session]) -> str:
    """
    L0：日期目录摘要（~50 tokens）
    用于检索引擎判断"这一天是否包含相关内容"。
    """
    topics = "\n".join(f"- {s.user_question[:80]}" for s in sessions)
    return (
        f"Date: {date}  |  Sessions: {len(sessions)}\n"
        f"Topics covered:\n{topics}"
    )


def build_session_abstract(s: Session) -> str:
    """
    L1：会话目录摘要（~100 tokens）
    用于向量检索的主要索引文本。
    """
    # 提取最终回答的第一个有意义的行（去掉 markdown 标题）
    first_line = ""
    for line in s.final_answer.splitlines():
        line = re.sub(r"^#+\s*", "", line.strip())
        if line and not line.startswith("|") and not line.startswith("-"):
            first_line = line[:200]
            break

    tools = ", ".join(dict.fromkeys(tc["name"] for tc in s.tool_calls)) or "none"
    return (
        f"Q: {s.user_question}\n"
        f"Date: {s.date} | Tools: {tools}\n"
        f"Answer: {first_line}"
    )


def build_session_overview(s: Session) -> str:
    """
    用于 Embedding 的富文本（比 abstract 更详细，覆盖工具调用过程）。
    本文本会被向量化，但不存储为 L1 摘要——只用于提升检索质量。
    """
    parts = [f"Question: {s.user_question}", f"Date: {s.date}", ""]

    if s.tool_calls:
        parts.append("Research steps:")
        for tc in s.tool_calls:
            parts.append(f"  [{tc['name']}] {str(tc['args'])[:200]}")
            if tc.get("result"):
                # 截取搜索结果的核心内容
                result_preview = str(tc["result"])[:400]
                parts.append(f"    → {result_preview}")
        parts.append("")

    parts.append("Final Answer:")
    # 取回答前 1200 字符用于 embedding
    answer_for_embed = s.final_answer[:1200]
    parts.append(answer_for_embed)

    return "\n".join(parts)


def build_session_content(s: Session) -> str:
    """
    L2：完整对话内容（全量）
    包含所有 tool calls、工具结果和最终回答。
    """
    parts = [
        f"# {s.user_question}",
        f"Session: {s.session_id} | Date: {s.date}",
        "",
    ]

    for msg in s.raw_messages:
        role = msg.get("role", "")
        ts = (msg.get("timestamp") or "")[:19]

        if role == "user":
            parts += [f"## User  [{ts}]", msg.get("content", ""), ""]

        elif role == "assistant":
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    parts += [
                        f"## Tool Call: {fn.get('name', '')}  [{ts}]",
                        f"Args: {fn.get('arguments', '')[:400]}",
                        "",
                    ]
            else:
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or "").strip()
                if reasoning:
                    parts += [
                        f"## Reasoning  [{ts}]",
                        reasoning[:500] + ("..." if len(reasoning) > 500 else ""),
                        "",
                    ]
                if content:
                    parts += [f"## Assistant  [{ts}]", content, ""]

        elif role == "tool":
            result = str(msg.get("content", ""))
            # 工具结果保留前 800 字符
            if len(result) > 800:
                result = result[:800] + "\n...(truncated)"
            parts += [f"## Tool Result: {msg.get('name', '')}  [{ts}]", result, ""]

    return "\n".join(parts)


# ──────────────────────────────────────────────────────────────────────────────
#  Vector Store（ChromaDB 封装）
# ──────────────────────────────────────────────────────────────────────────────

class VectorStore:
    """
    基于 ChromaDB 的层次化向量存储。

    每条记录的 metadata 字段：
        uri         完整路径，例如 conversations/2026-03-23/session-xxx/content.md
        level       0=日期目录  1=会话目录  2=内容文件
        parent_uri  父节点 URI（用于层次化检索的 where 过滤）
        abstract    显示用摘要（≤500 chars）
        date        YYYY-MM-DD
        session_id  会话 ID（L1/L2 才有）
        question    用户问题（L1/L2 才有）
        full_content 完整对话文本（仅 L2，≤4000 chars）
    """

    COLLECTION = "conversations"

    def __init__(self, db_path: str = "./conversation_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.col = self.client.get_or_create_collection(
            self.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        uri: str,
        embedding: List[float],
        abstract: str,
        level: int,
        parent_uri: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        meta: Dict[str, Any] = {
            "uri": uri,
            "level": level,
            "parent_uri": parent_uri,
            "abstract": abstract[:500],
        }
        if extra:
            meta.update(extra)

        self.col.upsert(
            ids=[hashlib.md5(uri.encode()).hexdigest()],
            embeddings=[embedding],
            documents=[abstract],
            metadatas=[meta],
        )

    def count(self) -> int:
        return self.col.count()


# ──────────────────────────────────────────────────────────────────────────────
#  Main Ingestion
# ──────────────────────────────────────────────────────────────────────────────

def ingest(jsonl_path: str, db_path: str, embed: EmbedFn) -> None:
    print(f"[ingest] Parsing {jsonl_path} ...")
    messages = parse_jsonl(jsonl_path)
    sessions = segment_sessions(messages)
    print(f"[ingest] {len(messages)} messages → {len(sessions)} sessions")

    store = VectorStore(db_path)

    # 按日期分组
    by_date: Dict[str, List[Session]] = defaultdict(list)
    for s in sessions:
        by_date[s.date].append(s)

    indexed = 0

    for date in sorted(by_date):
        date_sessions = by_date[date]
        date_uri = f"conversations/{date}"

        # ── L0：日期目录 ───────────────────────────────────────────────────
        date_abstract = build_date_abstract(date, date_sessions)
        date_emb = embed([date_abstract])[0]
        store.upsert(
            uri=date_uri,
            embedding=date_emb,
            abstract=date_abstract,
            level=0,
            parent_uri="conversations",
            extra={"date": date, "session_count": len(date_sessions)},
        )
        indexed += 1
        print(f"\n[{date}]  {len(date_sessions)} session(s)")

        for s in date_sessions:
            session_uri = f"{date_uri}/{s.session_id}"
            content_uri = f"{session_uri}/content.md"

            # ── L1：会话目录 ───────────────────────────────────────────────
            s_abstract = build_session_abstract(s)
            # 用更丰富的 overview 文本做 embedding，abstract 用于展示
            s_overview = build_session_overview(s)
            s_emb = embed([s_overview])[0]
            store.upsert(
                uri=session_uri,
                embedding=s_emb,
                abstract=s_abstract,
                level=1,
                parent_uri=date_uri,
                extra={
                    "date": date,
                    "session_id": s.session_id,
                    "question": s.user_question[:200],
                },
            )
            indexed += 1

            # ── L2：完整内容文件 ───────────────────────────────────────────
            full_content = build_session_content(s)
            # L2 使用与 L1 相同的 embedding（overview），查出 L2 时直接读 full_content
            store.upsert(
                uri=content_uri,
                embedding=s_emb,
                abstract=s_abstract,
                level=2,
                parent_uri=session_uri,
                extra={
                    "date": date,
                    "session_id": s.session_id,
                    "question": s.user_question[:200],
                    # ChromaDB metadata 值不能超过 4000 chars
                    "full_content": full_content[:4000],
                },
            )
            indexed += 1
            print(f"  ✓ {session_uri}")

    print(f"\n[ingest] Done. {indexed} entries indexed into {db_path}")
    print(f"         Breakdown: {len(by_date)} dates, {len(sessions)} sessions, "
          f"{len(sessions)} content files")


# ──────────────────────────────────────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Ingest conversation JSONL into a hierarchical vector store"
    )
    ap.add_argument("--input", required=True, help="Path to .jsonl file")
    ap.add_argument("--db-path", default="./conversation_db",
                    help="ChromaDB storage directory (default: ./conversation_db)")
    ap.add_argument("--embedder", choices=["openai", "local"], default="openai",
                    help="Embedding backend: openai (default) or local (sentence-transformers)")
    args = ap.parse_args()

    embed_fn = get_embedder(args.embedder)
    ingest(args.input, args.db_path, embed_fn)
