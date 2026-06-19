"""Baseline Agent (Agent A) – within-session memory only.

This agent deliberately has NO persistent memory:
- No ``User.md``
- No compact memory
- Forgets everything across different thread IDs

It serves as the fair comparison baseline for the Advanced Agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import build_chat_model


# ──────────────────────────────────────────────
# Per-thread state
# ──────────────────────────────────────────────

@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


# ──────────────────────────────────────────────
# Baseline Agent
# ──────────────────────────────────────────────

class BaselineAgent:
    """Agent A: within-session memory only.

    - Remembers messages within the same ``thread_id``
    - Has NO persistent ``User.md``
    - Has NO compact memory
    - Completely forgets facts when a new ``thread_id`` is used
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Optionally build a live LangChain agent
        self.langchain_agent = None
        if not force_offline:
            try:
                self._maybe_build_langchain_agent()
            except Exception:
                pass  # fall back to offline mode

    # ── public API ────────────────────────────

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting.

        If a live LangChain agent is available, route through it;
        otherwise use the deterministic offline path.
        """
        if self.langchain_agent and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Cumulative agent-generated token count for *thread_id*."""
        sess = self.sessions.get(thread_id)
        return sess.token_usage if sess else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Cumulative prompt-context tokens processed for *thread_id*."""
        sess = self.sessions.get(thread_id)
        return sess.prompt_tokens_processed if sess else 0

    def compaction_count(self, thread_id: str) -> int:
        """Baseline has no compact memory – always 0."""
        return 0

    def memory_file_size(self, user_id: str) -> int:
        """Baseline has no persistent file – always 0."""
        return 0

    # ── offline path ──────────────────────────

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline behaviour.

        - Stores every user message in the session
        - Generates a short echo-style reply
        - Accumulates token counts
        - Never remembers across thread IDs
        """
        if thread_id not in self.sessions:
            self.sessions[thread_id] = SessionState()
        sess = self.sessions[thread_id]

        # Record user message
        sess.messages.append({"role": "user", "content": message})

        # Estimate prompt context = entire conversation so far
        prompt_ctx = sum(estimate_tokens(m["content"]) for m in sess.messages)
        sess.prompt_tokens_processed += prompt_ctx

        # Generate a simple deterministic response
        response = self._offline_response(thread_id, message)
        sess.messages.append({"role": "assistant", "content": response})

        # Track agent tokens
        resp_tokens = estimate_tokens(response)
        sess.token_usage += resp_tokens

        return {
            "response": response,
            "agent_tokens": resp_tokens,
            "prompt_tokens": prompt_ctx,
        }

    def _offline_response(self, thread_id: str, message: str) -> str:
        """Generate a simple deterministic reply for offline mode.

        The baseline can only answer from the current thread's messages.
        """
        sess = self.sessions.get(thread_id)
        if not sess:
            return "Xin chào! Mình là baseline agent."

        # Check if the user is asking a recall question
        lower = message.lower()
        recall_keywords = ["tên", "nghề", "ở đâu", "nơi ở", "đồ uống", "món ăn",
                           "style", "nhắc lại", "nhớ", "corgi", "thú cưng"]
        is_recall = any(kw in lower for kw in recall_keywords)

        if is_recall:
            # Baseline can only search the current thread
            all_text = " ".join(m["content"] for m in sess.messages if m["role"] == "user")
            # Try to find relevant info in current thread
            hints = []
            if "tên" in lower and re.search(r"tên\s+(?:là\s+)?(\w+)", all_text):
                m = re.search(r"tên\s+(?:là\s+)?(\w+)", all_text)
                if m:
                    hints.append(f"Tên: {m.group(1)}")

            if hints:
                return "Theo thông tin trong cuộc trò chuyện này: " + "; ".join(hints)
            return "Mình không nhớ thông tin đó. Bạn có thể nhắc lại không?"

        return f"Đã nhận: {message[:80]}{'…' if len(message) > 80 else ''}"

    # ── live path (LangChain) ─────────────────

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route through the live LangChain agent."""
        from langchain_core.messages import HumanMessage

        if thread_id not in self.sessions:
            self.sessions[thread_id] = SessionState()
        sess = self.sessions[thread_id]

        sess.messages.append({"role": "user", "content": message})
        prompt_ctx = sum(estimate_tokens(m["content"]) for m in sess.messages)
        sess.prompt_tokens_processed += prompt_ctx

        config = {"configurable": {"thread_id": thread_id}}
        result = self.langchain_agent.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config,
        )
        response = result["messages"][-1].content

        sess.messages.append({"role": "assistant", "content": response})
        resp_tokens = estimate_tokens(response)
        sess.token_usage += resp_tokens

        return {
            "response": response,
            "agent_tokens": resp_tokens,
            "prompt_tokens": prompt_ctx,
        }

    def _maybe_build_langchain_agent(self) -> None:
        """Wire a simple LangGraph agent with InMemorySaver (no tools)."""
        from langgraph.prebuilt import create_react_agent
        from langgraph.checkpoint.memory import InMemorySaver

        llm = build_chat_model(self.config.model)
        memory = InMemorySaver()
        self.langchain_agent = create_react_agent(
            llm,
            tools=[],
            checkpointer=memory,
        )


# Needed for offline_response regex
import re
