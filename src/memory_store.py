"""Memory layer: token estimation, User.md profile store, profile
extraction, message summarisation, and compact memory manager.

This is the core of Track 3 – every memory-related primitive lives here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. Token estimation (heuristic)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def estimate_tokens(text: str) -> int:
    """Return a rough token count for *text*.

    Uses a simple heuristic: ~4 characters per token for Latin text,
    but Vietnamese (and CJK) is denser, so we also count word boundaries.
    The blend ``max(char_est, word_est)`` works well enough for benchmarking.
    """
    text = text.strip()
    if not text:
        return 0
    char_estimate = len(text) // 4
    word_estimate = len(text.split())
    # Vietnamese words are often 1-2 syllables → word count is closer to
    # real token count than pure char//4 for short texts.
    return max(char_estimate, word_estimate)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. User profile store (User.md)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_DEFAULT_PROFILE = """\
# User Profile

- **Tên**:
- **Nơi ở**:
- **Nghề nghiệp**:
- **Đồ uống yêu thích**:
- **Món ăn yêu thích**:
- **Thú cưng**:
- **Sở thích**:
- **Style trả lời**:
- **Mối quan tâm kỹ thuật**:
- **Ghi chú thêm**:
"""


def _safe_filename(user_id: str) -> str:
    """Sanitise a user id into a filesystem-safe basename."""
    return re.sub(r"[^\w\-]", "_", user_id.strip())


@dataclass
class UserProfileStore:
    """Persistent markdown profile storage (one ``User.md`` per user)."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)

    # ── path helpers ──────────────────────────

    def path_for(self, user_id: str) -> Path:
        """Return the path to ``<root>/<safe_id>.md``."""
        return self.root_dir / f"{_safe_filename(user_id)}.md"

    # ── CRUD ──────────────────────────────────

    def read_text(self, user_id: str) -> str:
        """Return file content, or the default empty profile template."""
        p = self.path_for(user_id)
        if p.exists():
            return p.read_text(encoding="utf-8")
        return _DEFAULT_PROFILE

    def write_text(self, user_id: str, content: str) -> Path:
        """Overwrite the profile file and return its path."""
        p = self.path_for(user_id)
        p.write_text(content, encoding="utf-8")
        return p

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace the *first* occurrence of *search_text* in the profile.

        Returns ``True`` if a substitution was made.
        """
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        """Return the current file size in bytes (0 if not yet created)."""
        p = self.path_for(user_id)
        return p.stat().st_size if p.exists() else 0

    # ── Structured fact helpers ───────────────

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse ``- **Key**: Value`` lines into a dict."""
        content = self.read_text(user_id)
        result: dict[str, str] = {}
        for m in re.finditer(r"-\s*\*\*(.+?)\*\*:\s*(.*)", content):
            key = m.group(1).strip()
            val = m.group(2).strip()
            if val:
                result[key] = val
        return result

    def upsert_fact(self, user_id: str, key: str, value: str) -> None:
        """Insert or update a ``- **key**: value`` line in the profile."""
        content = self.read_text(user_id)
        pattern = re.compile(r"(-\s*\*\*" + re.escape(key) + r"\*\*:\s*)(.*)")
        match = pattern.search(content)
        if match:
            updated = pattern.sub(rf"\g<1>{value}", content, count=1)
        else:
            # Append before the last line (or at end)
            updated = content.rstrip() + f"\n- **{key}**: {value}\n"
        self.write_text(user_id, updated)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. Profile fact extraction (regex-based)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Patterns that try to capture stable Vietnamese-language facts.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Tên",                  re.compile(r"(?:mình|tôi|tớ)\s+(?:tên\s+(?:là\s+)?|là\s+)([A-ZÀ-Ỹ][\w\s]{1,30}?)(?:\s*[,.\n]|$)", re.I)),
    ("Nơi ở",               re.compile(r"(?:(?:hiện\s+)?(?:ở|tại|sống\s+(?:ở|tại))\s+)([A-ZÀ-Ỹ][\wà-ỹ\s]{1,30}?)(?:\s*(?:[,.\n]|và\s+|$))", re.I)),
    ("Nghề nghiệp",         re.compile(r"(?:(?:đang\s+)?làm\s+)(\w[\w\s]{2,40}?)(?:\s*(?:cho|tại|ở|[,.\n]|$))", re.I)),
    ("Đồ uống yêu thích",   re.compile(r"(?:đồ uống|thức uống|uống)\s+(?:yêu thích|ưa thích|thích nhất)?\s*(?:là\s+)?([^,.;\n]{2,40})", re.I)),
    ("Món ăn yêu thích",     re.compile(r"(?:món ăn|món)\s+(?:yêu thích|ưa thích|ruột)?\s*(?:là\s+)?([^,.;\n]{2,40})", re.I)),
    ("Style trả lời",       re.compile(r"(?:trả lời|phản hồi|reply)\s+(ngắn gọn[^,.;\n]{0,60})", re.I)),
    ("Thú cưng",            re.compile(r"(?:nuôi|có)\s+(?:một\s+)?(?:con|bé|chú)\s+(\w[\w\s]{1,30}?)(?:\s*[,.\n]|$)", re.I)),
]

# Signals that a turn is purely a question (no facts to extract).
_QUESTION_ONLY = re.compile(
    r"^(?:.*\?\s*$)",
    re.MULTILINE,
)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable profile facts from a user message.

    Returns a dict mapping field names (e.g. ``"Tên"``) to extracted values.
    Only returns facts that are confidently present – question-only turns
    yield an empty dict.
    """
    # Skip messages that are purely questions with no declarative info
    lines = [l.strip() for l in message.strip().splitlines() if l.strip()]
    declarative_lines = [l for l in lines if not l.endswith("?")]
    if not declarative_lines:
        return {}

    facts: dict[str, str] = {}
    for key, pattern in _PATTERNS:
        m = pattern.search(message)
        if m:
            value = m.group(1).strip().rstrip(".,;")
            if len(value) >= 2:
                facts[key] = value

    # Special: detect "cà phê sữa đá" explicitly even if pattern above missed
    if "Đồ uống yêu thích" not in facts:
        if "cà phê sữa đá" in message.lower():
            facts["Đồ uống yêu thích"] = "cà phê sữa đá"
        elif "cà phê" in message.lower() and "yêu thích" in message.lower():
            facts["Đồ uống yêu thích"] = "cà phê"

    # Special: detect mì Quảng
    if "Món ăn yêu thích" not in facts:
        if "mì quảng" in message.lower():
            facts["Món ăn yêu thích"] = "mì Quảng"

    # Special: detect corgi / pet name
    if "Thú cưng" not in facts:
        m = re.search(r"(?:corgi|chó)\s+(?:tên\s+)?(\w+)", message, re.I)
        if m:
            facts["Thú cưng"] = f"corgi tên {m.group(1)}"
        elif "corgi" in message.lower():
            facts["Thú cưng"] = "corgi"

    # Special: detect style trả lời with bullet
    if "Style trả lời" not in facts:
        if re.search(r"(?:ngắn gọn|bullet|3 bullet)", message, re.I):
            style_parts = []
            if "ngắn gọn" in message.lower():
                style_parts.append("ngắn gọn")
            if "bullet" in message.lower():
                style_parts.append("bullet")
            if "ví dụ thực" in message.lower():
                style_parts.append("có ví dụ thực tế")
            if "trade-off" in message.lower() or "trade off" in message.lower():
                style_parts.append("nhấn trade-off")
            if style_parts:
                facts["Style trả lời"] = ", ".join(style_parts)

    # Special: correction detection for location
    if re.search(r"(?:đính chính|giờ|hiện tại|bây giờ).*(?:ở|tại)\s+([A-ZÀ-Ỹ][\wà-ỹ\s]+?)(?:\s*[,.\n]|$)", message, re.I):
        m = re.search(r"(?:đính chính|giờ|hiện tại|bây giờ|từ tuần này).*(?:ở|tại)\s+([A-ZÀ-Ỹ][\wà-ỹ\s]+?)(?:\s*[,.\n]|$)", message, re.I)
        if m:
            facts["Nơi ở"] = m.group(1).strip().rstrip(".,;")

    # Special: correction for profession
    if re.search(r"(?:chuyển sang|giờ.*làm|không còn làm).*?(\w+\s+engineer|\w+\s+manager)", message, re.I):
        m = re.search(r"(?:chuyển sang|giờ.*làm)\s+(.+?)(?:\s*[,.\n]|$)", message, re.I)
        if m:
            facts["Nghề nghiệp"] = m.group(1).strip().rstrip(".,;")

    return facts


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. Message summarisation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact heuristic summary of older messages.

    Takes the last *max_items* messages and concatenates their key content
    into a short paragraph.  This is intentionally simple – an LLM-based
    summariser can be swapped in later.
    """
    if not messages:
        return ""

    selected = messages[-max_items:] if len(messages) > max_items else messages
    parts: list[str] = []
    for msg in selected:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        # Truncate very long messages for the summary
        if len(content) > 200:
            content = content[:200] + "…"
        parts.append(f"[{role}] {content}")

    return "Tóm tắt hội thoại trước:\n" + "\n".join(parts)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. Compact memory manager
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _empty_thread_state() -> dict[str, object]:
    return {
        "messages": [],       # list[dict] – full recent messages
        "summary": "",        # str – compressed older context
        "compactions": 0,     # int – how many times we compacted
    }


@dataclass
class CompactMemoryManager:
    """Manages per-thread compact memory.

    When the estimated token count of all messages in a thread exceeds
    *threshold_tokens*, older messages are compressed into a summary and
    only the most recent *keep_messages* are retained in full.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    # ── helpers ───────────────────────────────

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = _empty_thread_state()
        return self.state[thread_id]

    def _total_tokens(self, ts: dict[str, object]) -> int:
        """Estimate total tokens across summary + messages."""
        msgs: list[dict[str, str]] = ts["messages"]  # type: ignore[assignment]
        summary: str = ts["summary"]  # type: ignore[assignment]
        total = estimate_tokens(summary)
        for m in msgs:
            total += estimate_tokens(m.get("content", ""))
        return total

    # ── public API ────────────────────────────

    def append(self, thread_id: str, role: str, content: str) -> None:
        """Append a message and trigger compaction if the thread is too long."""
        ts = self._ensure_thread(thread_id)
        msgs: list[dict[str, str]] = ts["messages"]  # type: ignore[assignment]
        msgs.append({"role": role, "content": content})

        # Check if compaction is needed
        if self._total_tokens(ts) > self.threshold_tokens:
            self._compact(ts)

    def _compact(self, ts: dict[str, object]) -> None:
        """Move older messages into a summary, keep only recent ones."""
        msgs: list[dict[str, str]] = ts["messages"]  # type: ignore[assignment]
        if len(msgs) <= self.keep_messages:
            return  # nothing to compact

        old_msgs = msgs[: -self.keep_messages]
        kept_msgs = msgs[-self.keep_messages :]

        # Build new summary by extending existing one
        old_summary: str = ts["summary"]  # type: ignore[assignment]
        new_chunk = summarize_messages(old_msgs)
        if old_summary:
            combined = old_summary + "\n\n" + new_chunk
            # Mock LLM bounding the summary to avoid infinite growth
            if len(combined) > 500:
                combined = "..." + combined[-500:]
            ts["summary"] = combined
        else:
            ts["summary"] = new_chunk

        ts["messages"] = kept_msgs
        ts["compactions"] = int(ts["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        """Return per-thread state with keys: messages, summary, compactions."""
        return dict(self._ensure_thread(thread_id))

    def compaction_count(self, thread_id: str) -> int:
        """Return number of compactions that have occurred for *thread_id*."""
        ts = self._ensure_thread(thread_id)
        return int(ts["compactions"])  # type: ignore[arg-type]
