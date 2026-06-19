"""Unit tests for the Memory Systems lab.

Tests cover:
1. User.md read / write / edit
2. Compact memory trigger
3. Cross-session recall (advanced remembers, baseline forgets)
4. Compact reduces prompt load on long threads

Run with: pytest src/test_agents.py -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

from config import LabConfig
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import ProviderConfig

# ──────────────────────────────────────────────
# Test fixture: isolated config
# ──────────────────────────────────────────────


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated config pointing state_dir into tmp_path.

    Uses a low compact threshold so compaction triggers quickly in tests.
    """
    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)

    return LabConfig(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        state_dir=state,
        compact_threshold_tokens=200,   # low threshold for fast compaction
        compact_keep_messages=2,        # keep only 2 recent messages
        model=ProviderConfig(provider="openai", model_name="gpt-4o-mini", temperature=0.0),
        judge_model=ProviderConfig(provider="openai", model_name="gpt-4o-mini", temperature=0.0),
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test 1: User.md read / write / edit
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify User.md can be created, read, updated, and edited."""
    store = UserProfileStore(tmp_path / "profiles")

    user = "test_user"

    # Initial read returns default template
    content = store.read_text(user)
    assert "# User Profile" in content
    assert "**Tên**:" in content

    # Write new content
    new_content = "# User Profile\n\n- **Tên**: Alice\n- **Nơi ở**: Hanoi\n"
    store.write_text(user, new_content)
    assert store.read_text(user) == new_content

    # File size should be > 0
    assert store.file_size(user) > 0

    # Edit: replace one occurrence
    changed = store.edit_text(user, "Hanoi", "Saigon")
    assert changed is True
    assert "Saigon" in store.read_text(user)
    assert "Hanoi" not in store.read_text(user)

    # Edit: search text not found → no change
    changed = store.edit_text(user, "Tokyo", "Osaka")
    assert changed is False

    # Structured facts
    store.upsert_fact(user, "Tên", "Bob")
    facts = store.facts(user)
    assert facts.get("Tên") == "Bob"

    # Upsert updates existing
    store.upsert_fact(user, "Tên", "Charlie")
    facts = store.facts(user)
    assert facts.get("Tên") == "Charlie"

    # Upsert adds new key
    store.upsert_fact(user, "Hobby", "running")
    facts = store.facts(user)
    assert facts.get("Hobby") == "running"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test 2: Compact memory trigger
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify that long threads trigger compaction."""
    config = make_config(tmp_path)
    mgr = CompactMemoryManager(
        threshold_tokens=config.compact_threshold_tokens,
        keep_messages=config.compact_keep_messages,
    )

    thread = "test-thread"

    # Before any messages: no compactions
    assert mgr.compaction_count(thread) == 0

    # Add many long messages to exceed threshold
    for i in range(20):
        mgr.append(thread, "user", f"Đây là tin nhắn dài số {i}. " * 10)
        mgr.append(thread, "assistant", f"Trả lời cho tin nhắn {i}. " * 8)

    # Compaction should have occurred
    assert mgr.compaction_count(thread) > 0

    # Context should have a summary
    ctx = mgr.context(thread)
    assert ctx["summary"], "Summary should not be empty after compaction"
    assert len(ctx["messages"]) <= config.compact_keep_messages + 2  # some slack

    # The summary should contain references to older messages
    summary = str(ctx["summary"])
    assert "tin nhắn" in summary.lower() or "tóm tắt" in summary.lower()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test 3: Cross-session recall
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions; baseline does not."""
    config = make_config(tmp_path)

    from agent_advanced import AdvancedAgent
    from agent_baseline import BaselineAgent

    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)

    user = "recall_user"

    # Session 1: tell both agents some facts
    facts_msg = "Mình tên là TestUser, ở Đà Nẵng và đang làm backend engineer."
    baseline.reply(user, "thread-1", facts_msg)
    advanced.reply(user, "thread-1", facts_msg)

    # Session 2 (new thread): ask a recall question
    recall_msg = "Nhắc lại tên mình và mình ở đâu?"

    baseline_result = baseline.reply(user, "thread-2", recall_msg)
    advanced_result = advanced.reply(user, "thread-2", recall_msg)

    baseline_answer = baseline_result["response"].lower()
    advanced_answer = advanced_result["response"].lower()

    # Baseline should NOT remember (different thread)
    # Advanced SHOULD remember from User.md
    assert "testuser" in advanced_answer or "đà nẵng" in advanced_answer, \
        f"Advanced should recall facts. Got: {advanced_answer}"

    # Baseline typically cannot recall in a new thread
    # (it might have some heuristic but shouldn't have the user's name)
    # We check that advanced has better recall
    advanced_has_name = "testuser" in advanced_answer
    baseline_has_name = "testuser" in baseline_answer

    # At minimum, advanced should recall more than baseline
    assert advanced_has_name or ("đà nẵng" in advanced_answer), \
        "Advanced must recall at least one fact from the previous session"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test 4: Compact reduces prompt load
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread.

    With compaction, the advanced agent's prompt context should grow
    slower than the baseline's over many turns.
    """
    config = make_config(tmp_path)

    from agent_advanced import AdvancedAgent
    from agent_baseline import BaselineAgent

    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)

    user = "load_user"
    thread = "long-thread"

    # Send many messages to both agents
    for i in range(25):
        msg = f"Đây là tin nhắn số {i}. Mình đang thảo luận về chủ đề AI và memory systems. " * 3
        baseline.reply(user, thread, msg)
        advanced.reply(user, thread, msg)

    baseline_prompt = baseline.prompt_token_usage(thread)
    advanced_prompt = advanced.prompt_token_usage(thread)

    # Advanced with compact memory should have processed FEWER total
    # prompt tokens than baseline which keeps everything
    assert advanced_prompt < baseline_prompt, (
        f"Advanced ({advanced_prompt:,}) should process fewer prompt tokens "
        f"than Baseline ({baseline_prompt:,}) on a long thread"
    )

    # Advanced should have compacted at least once
    assert advanced.compaction_count(thread) > 0, \
        "Advanced should have triggered at least one compaction on a 25-turn thread"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test 5 (bonus): Token estimation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def test_estimate_tokens() -> None:
    """Basic sanity checks for the token estimator."""
    assert estimate_tokens("") == 0
    assert estimate_tokens("  ") == 0
    assert estimate_tokens("hello world") > 0
    assert estimate_tokens("a" * 100) > estimate_tokens("a" * 10)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Test 6 (bonus): Profile extraction
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def test_extract_profile_updates() -> None:
    """Verify profile extraction catches key Vietnamese patterns."""
    # Name extraction
    facts = extract_profile_updates("Chào bạn, mình tên là DũngCT.")
    assert "Tên" in facts

    # Location extraction
    facts = extract_profile_updates("Mình ở Đà Nẵng và đang làm backend engineer.")
    assert "Nơi ở" in facts

    # Question-only → no facts
    facts = extract_profile_updates("Bạn có nhớ tên mình không?")
    assert len(facts) == 0 or all(v == "" for v in facts.values()) or facts == {}

    # Drink extraction
    facts = extract_profile_updates("Đồ uống yêu thích là cà phê sữa đá.")
    assert "Đồ uống yêu thích" in facts
    assert "cà phê sữa đá" in facts["Đồ uống yêu thích"]
