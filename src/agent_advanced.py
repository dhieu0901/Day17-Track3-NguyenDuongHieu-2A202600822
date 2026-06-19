"""Advanced Agent (Agent B) – three memory layers.

Memory architecture:
1. **Short-term**: within-session message history (same as baseline)
2. **Persistent**: ``User.md`` on disk via ``UserProfileStore``
3. **Compact**: ``CompactMemoryManager`` compresses long threads

The advanced agent extracts stable profile facts from each message,
persists them to ``User.md``, and uses compact memory to keep prompt
token usage under control during very long conversations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


# ──────────────────────────────────────────────
# Agent context
# ──────────────────────────────────────────────

@dataclass
class AgentContext:
    user_id: str
    memory_path: str


# ──────────────────────────────────────────────
# Advanced Agent
# ──────────────────────────────────────────────

class AdvancedAgent:
    """Agent B: short-term + persistent User.md + compact memory.

    Required memory layers:
    1. within-session memory (messages in CompactMemoryManager)
    2. persistent ``User.md`` via UserProfileStore
    3. compact memory – automatic summarisation of old messages
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline

        # Persistent profile store
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")

        # Compact memory manager
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )

        # Token counters per thread
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # Optionally build a live LangChain agent
        self.langchain_agent = None
        if not force_offline:
            try:
                self._maybe_build_langchain_agent()
            except Exception:
                pass

    # ── public API ────────────────────────────

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""
        if self.langchain_agent and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Cumulative agent-generated tokens for *thread_id*."""
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        """Cumulative prompt-context tokens processed for *thread_id*."""
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        """Current ``User.md`` file size in bytes."""
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        """Number of compact-memory compactions for *thread_id*."""
        return self.compact_memory.compaction_count(thread_id)

    # ── offline path ──────────────────────────

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path – the core of the lab.

        Steps:
        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into ``User.md``.
        3. Append the message into compact memory.
        4. Estimate prompt-context load.
        5. Generate a response that can answer long-term recall questions.
        6. Append assistant reply and update token counters.
        """
        # 1. Extract and persist facts
        facts = extract_profile_updates(message)
        for key, value in facts.items():
            self.profile_store.upsert_fact(user_id, key, value)

        # 2. Append user message to compact memory
        self.compact_memory.append(thread_id, "user", message)

        # 3. Estimate prompt context
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        # 4. Generate response using persisted memory
        response = self._offline_response(user_id, thread_id, message)

        # 5. Append assistant reply
        self.compact_memory.append(thread_id, "assistant", response)
        resp_tokens = estimate_tokens(response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + resp_tokens
        )

        return {
            "response": response,
            "agent_tokens": resp_tokens,
            "prompt_tokens": prompt_tokens,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate the context carried into one turn.

        Includes:
        - ``User.md`` content
        - Compact summary text
        - Recent kept messages
        """
        # User.md profile
        profile_text = self.profile_store.read_text(user_id)
        profile_tokens = estimate_tokens(profile_text)

        # Compact memory context
        ctx = self.compact_memory.context(thread_id)
        summary_tokens = estimate_tokens(str(ctx.get("summary", "")))
        msgs: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        msg_tokens = sum(estimate_tokens(m.get("content", "")) for m in msgs)

        return profile_tokens + summary_tokens + msg_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic answer using persisted memory.

        The advanced agent CAN answer cross-session recall questions by
        reading from ``User.md``.
        """
        lower = message.lower()

        # Load profile facts
        facts = self.profile_store.facts(user_id)

        # Check if user is asking a recall question
        recall_keywords = [
            "tên", "nghề", "ở đâu", "nơi ở", "đồ uống", "món ăn",
            "style", "nhắc lại", "nhớ", "corgi", "thú cưng", "mô tả",
            "tóm tắt", "là ai", "hiện tại", "yêu thích",
        ]
        is_recall = any(kw in lower for kw in recall_keywords)

        if is_recall:
            # Build answer from User.md facts
            parts = []
            if "tên" in lower or "là ai" in lower or "tóm tắt" in lower or "mô tả" in lower:
                if "Tên" in facts:
                    parts.append(f"Tên: {facts['Tên']}")
            if "nghề" in lower or "làm gì" in lower or "tóm tắt" in lower or "mô tả" in lower or "hiện tại" in lower:
                if "Nghề nghiệp" in facts:
                    parts.append(f"Nghề nghiệp hiện tại: {facts['Nghề nghiệp']}")
            if "ở đâu" in lower or "nơi ở" in lower or "tóm tắt" in lower or "hiện tại" in lower:
                if "Nơi ở" in facts:
                    parts.append(f"Nơi ở hiện tại: {facts['Nơi ở']}")
            if "đồ uống" in lower or "uống" in lower or "tóm tắt" in lower or "yêu thích" in lower:
                if "Đồ uống yêu thích" in facts:
                    parts.append(f"Đồ uống yêu thích: {facts['Đồ uống yêu thích']}")
            if "món ăn" in lower or "ăn" in lower or "tóm tắt" in lower or "yêu thích" in lower:
                if "Món ăn yêu thích" in facts:
                    parts.append(f"Món ăn yêu thích: {facts['Món ăn yêu thích']}")
            if "style" in lower or "trả lời" in lower or "tóm tắt" in lower:
                if "Style trả lời" in facts:
                    parts.append(f"Style trả lời: {facts['Style trả lời']}")
            if "corgi" in lower or "thú cưng" in lower or "nuôi" in lower or "tóm tắt" in lower:
                if "Thú cưng" in facts:
                    parts.append(f"Thú cưng: {facts['Thú cưng']}")
            if "quan tâm" in lower or "tóm tắt" in lower or "mô tả" in lower:
                if "Mối quan tâm kỹ thuật" in facts:
                    parts.append(f"Mối quan tâm: {facts['Mối quan tâm kỹ thuật']}")

            # If recall is very generic (tóm tắt / mô tả / là ai), include all
            if any(kw in lower for kw in ["tóm tắt", "mô tả", "là ai", "nhắc lại giúp"]):
                parts = []
                for k, v in facts.items():
                    if v:
                        parts.append(f"{k}: {v}")

            if parts:
                return "Dựa trên thông tin mình đã ghi nhớ:\n- " + "\n- ".join(parts)
            else:
                return "Mình chưa có thông tin đó trong hồ sơ. Bạn có thể cho mình biết thêm?"

        # Non-recall: acknowledge and note what we stored
        if facts:
            stored = ", ".join(f"{k}={v}" for k, v in facts.items())
            return f"Đã ghi nhận và lưu: {stored}. Mình sẽ nhớ thông tin này cho các cuộc trò chuyện sau."

        return f"Đã nhận: {message[:80]}{'…' if len(message) > 80 else ''}"

    # ── live path (LangChain) ─────────────────

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route through the live LangChain agent with memory tools."""
        from langchain_core.messages import HumanMessage, SystemMessage

        # Extract and persist facts
        facts = extract_profile_updates(message)
        for key, value in facts.items():
            self.profile_store.upsert_fact(user_id, key, value)

        # Append to compact memory
        self.compact_memory.append(thread_id, "user", message)

        # Build context-enriched prompt
        profile = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary = ctx.get("summary", "")

        system_parts = [
            "Bạn là một AI assistant có khả năng nhớ dài hạn.",
            "Đây là hồ sơ người dùng hiện tại:",
            profile,
        ]
        if summary:
            system_parts.append(f"\nTóm tắt hội thoại trước:\n{summary}")

        system_msg = SystemMessage(content="\n".join(system_parts))

        # Estimate prompt tokens
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        config = {"configurable": {"thread_id": thread_id}}
        result = self.langchain_agent.invoke(
            {"messages": [system_msg, HumanMessage(content=message)]},
            config=config,
        )
        response = result["messages"][-1].content

        # Append assistant reply
        self.compact_memory.append(thread_id, "assistant", response)
        resp_tokens = estimate_tokens(response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + resp_tokens
        )

        return {
            "response": response,
            "agent_tokens": resp_tokens,
            "prompt_tokens": prompt_tokens,
        }

    def _maybe_build_langchain_agent(self) -> None:
        """Wire a live agent with tools and compact middleware.

        Uses:
        - ``build_chat_model()`` for the selected provider
        - ``InMemorySaver`` for short-term thread state
        - Dynamic system prompt that injects User.md profile
        """
        from langchain_core.tools import tool
        from langgraph.prebuilt import create_react_agent
        from langgraph.checkpoint.memory import InMemorySaver

        store = self.profile_store

        @tool
        def read_user_profile(user_id: str) -> str:
            """Read the User.md profile for a given user."""
            return store.read_text(user_id)

        @tool
        def update_user_fact(user_id: str, key: str, value: str) -> str:
            """Update or add a fact in the user profile."""
            store.upsert_fact(user_id, key, value)
            return f"Updated {key} = {value}"

        llm = build_chat_model(self.config.model)
        memory = InMemorySaver()
        self.langchain_agent = create_react_agent(
            llm,
            tools=[read_user_profile, update_user_fact],
            checkpointer=memory,
        )
