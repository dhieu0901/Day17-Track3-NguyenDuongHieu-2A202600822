"""Benchmark runner – Standard + Long-Context Stress.

Runs both Baseline and Advanced agents over the same datasets and
produces a comparison table with six required columns:

1. Agent tokens only
2. Prompt tokens processed
3. Cross-session recall
4. Response quality
5. Memory growth (bytes)
6. Compactions
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


# ──────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────

@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


# ──────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────

def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────
# Scoring helpers
# ──────────────────────────────────────────────

def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0 / 0.5 / 1.0 depending on how many expected facts appear.

    - 1.0 if ALL expected strings are found in the answer
    - 0.5 if at least half are found
    - 0.0 otherwise
    """
    if not expected:
        return 1.0

    answer_lower = answer.lower()
    found = sum(1 for e in expected if e.lower() in answer_lower)
    ratio = found / len(expected)

    if ratio >= 1.0:
        return 1.0
    if ratio >= 0.5:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight quality score for offline mode.

    Combines:
    - recall coverage (60% weight)
    - answer length penalty for very short answers (20% weight)
    - structure bonus for bullet points (20% weight)
    """
    if not answer.strip():
        return 0.0

    # Recall component
    answer_lower = answer.lower()
    if expected:
        found = sum(1 for e in expected if e.lower() in answer_lower)
        recall_ratio = found / len(expected)
    else:
        recall_ratio = 0.5

    # Length component (penalise very short answers)
    length_score = min(len(answer) / 100, 1.0)

    # Structure bonus
    structure_score = 0.5
    if "-" in answer or "•" in answer or "\n" in answer:
        structure_score = 1.0

    return 0.6 * recall_ratio + 0.2 * length_score + 0.2 * structure_score


# ──────────────────────────────────────────────
# Benchmark runner
# ──────────────────────────────────────────────

def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate one agent over many conversations.

    Steps:
    1. Feed all turns to the agent (each conversation = one thread).
    2. Track agent tokens and prompt tokens.
    3. Ask recall questions in a fresh thread.
    4. Compute average recall and quality scores.
    5. Record memory file growth and compaction count.
    """
    total_agent_tokens = 0
    total_prompt_tokens = 0
    total_compactions = 0
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    # Determine user_id from the first conversation
    primary_user_id = conversations[0].get("user_id", "unknown") if conversations else "unknown"

    # Memory size before benchmark
    initial_memory = 0
    if hasattr(agent, "memory_file_size"):
        initial_memory = agent.memory_file_size(primary_user_id)

    for conv in conversations:
        conv_id = conv["id"]
        user_id = conv.get("user_id", "unknown")
        thread_id = f"bench-{conv_id}"
        turns = conv.get("turns", [])
        recall_questions = conv.get("recall_questions", [])

        # ── Feed all turns ────────────────────
        for turn in turns:
            result = agent.reply(user_id, thread_id, turn)
            total_agent_tokens += result.get("agent_tokens", 0)
            total_prompt_tokens += result.get("prompt_tokens", 0)

        # Track compactions
        total_compactions += agent.compaction_count(thread_id)

        # ── Recall questions (in a NEW thread) ─
        for rq in recall_questions:
            recall_thread = f"recall-{conv_id}-{rq['question'][:20]}"
            result = agent.reply(user_id, recall_thread, rq["question"])
            answer = result.get("response", "")
            expected = rq.get("expected_contains", [])

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

            total_agent_tokens += result.get("agent_tokens", 0)
            total_prompt_tokens += result.get("prompt_tokens", 0)

    # Memory size after benchmark
    final_memory = 0
    if hasattr(agent, "memory_file_size"):
        final_memory = agent.memory_file_size(primary_user_id)

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=round(avg_recall, 3),
        response_quality=round(avg_quality, 3),
        memory_growth_bytes=final_memory - initial_memory,
        compactions=total_compactions,
    )


# ──────────────────────────────────────────────
# Output formatting
# ──────────────────────────────────────────────

def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a readable markdown table."""
    try:
        from tabulate import tabulate
        headers = [
            "Agent",
            "Agent tokens only",
            "Prompt tokens processed",
            "Cross-session recall",
            "Response quality",
            "Memory growth (bytes)",
            "Compactions",
        ]
        table_data = []
        for r in rows:
            table_data.append([
                r.agent_name,
                f"{r.agent_tokens_only:,}",
                f"{r.prompt_tokens_processed:,}",
                f"{r.recall_score:.1%}",
                f"{r.response_quality:.1%}",
                f"{r.memory_growth_bytes:,}",
                r.compactions,
            ])
        return tabulate(table_data, headers=headers, tablefmt="github")
    except ImportError:
        # Fallback: simple text
        lines = []
        for r in rows:
            lines.append(
                f"{r.agent_name}: tokens={r.agent_tokens_only}, "
                f"prompt={r.prompt_tokens_processed}, "
                f"recall={r.recall_score:.1%}, "
                f"quality={r.response_quality:.1%}, "
                f"mem={r.memory_growth_bytes}B, "
                f"compactions={r.compactions}"
            )
        return "\n".join(lines)


# ──────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────

def main() -> None:
    """Run both benchmark suites and print comparison tables.

    1. Standard Benchmark   – data/conversations.json
    2. Long-Context Stress  – data/advanced_long_context.json
    """
    config = load_config(Path(__file__).resolve().parent.parent)

    # ── Standard Benchmark ────────────────────
    print("=" * 70)
    print("  STANDARD BENCHMARK")
    print("=" * 70)

    std_convs = load_conversations(config.data_dir / "conversations.json")

    baseline_std = BaselineAgent(config=config, force_offline=True)
    advanced_std = AdvancedAgent(config=config, force_offline=True)

    row_baseline = run_agent_benchmark("Baseline", baseline_std, std_convs, config)
    row_advanced = run_agent_benchmark("Advanced", advanced_std, std_convs, config)

    print(format_rows([row_baseline, row_advanced]))
    print()

    # ── Analysis ──────────────────────────────
    print("📊 Phân tích Standard Benchmark:")
    print(f"  • Advanced recall ({row_advanced.recall_score:.0%}) vs Baseline ({row_baseline.recall_score:.0%})")
    if row_advanced.recall_score > row_baseline.recall_score:
        print("    → Advanced nhớ tốt hơn nhờ User.md bền vững")
    print(f"  • Advanced dùng {row_advanced.prompt_tokens_processed:,} prompt tokens"
          f" vs Baseline {row_baseline.prompt_tokens_processed:,}")
    if row_advanced.prompt_tokens_processed > row_baseline.prompt_tokens_processed:
        print("    → Advanced tốn hơn ở hội thoại ngắn vì phải kéo User.md + summary")
    print(f"  • Memory growth: Advanced +{row_advanced.memory_growth_bytes:,} bytes")
    print()

    # ── Long-Context Stress Benchmark ─────────
    print("=" * 70)
    print("  LONG-CONTEXT STRESS BENCHMARK")
    print("=" * 70)

    stress_convs = load_conversations(config.data_dir / "advanced_long_context.json")

    baseline_stress = BaselineAgent(config=config, force_offline=True)
    advanced_stress = AdvancedAgent(config=config, force_offline=True)

    row_baseline_s = run_agent_benchmark("Baseline (stress)", baseline_stress, stress_convs, config)
    row_advanced_s = run_agent_benchmark("Advanced (stress)", advanced_stress, stress_convs, config)

    print(format_rows([row_baseline_s, row_advanced_s]))
    print()

    # ── Stress Analysis ───────────────────────
    print("📊 Phân tích Stress Benchmark:")
    print(f"  • Baseline prompt tokens: {row_baseline_s.prompt_tokens_processed:,}")
    print(f"  • Advanced prompt tokens: {row_advanced_s.prompt_tokens_processed:,}")
    if row_advanced_s.prompt_tokens_processed < row_baseline_s.prompt_tokens_processed:
        savings = row_baseline_s.prompt_tokens_processed - row_advanced_s.prompt_tokens_processed
        print(f"    → Compact memory tiết kiệm {savings:,} prompt tokens ({savings / max(row_baseline_s.prompt_tokens_processed, 1):.0%})")
    print(f"  • Advanced compactions: {row_advanced_s.compactions}")
    print(f"  • Advanced recall: {row_advanced_s.recall_score:.0%} vs Baseline: {row_baseline_s.recall_score:.0%}")
    print(f"  • Memory growth: Advanced +{row_advanced_s.memory_growth_bytes:,} bytes")
    print()

    # ── Overall Summary ───────────────────────
    print("=" * 70)
    print("  TỔNG KẾT")
    print("=" * 70)
    print()
    print("1. Advanced có recall tốt hơn Baseline nhờ User.md lưu facts bền vững")
    print("   qua các session. Baseline quên hoàn toàn khi chuyển thread.")
    print()
    print("2. Ở hội thoại ngắn (Standard), Advanced có thể tốn hơn Baseline")
    print("   về prompt tokens vì phải kéo thêm User.md + summary vào context.")
    print()
    print("3. Ở hội thoại rất dài (Stress), compact memory giúp Advanced")
    print("   kiểm soát prompt tokens bằng cách nén lịch sử cũ thành summary.")
    print("   Baseline phải giữ toàn bộ messages → prompt cost tăng tuyến tính.")
    print()
    print("4. Memory file (User.md) tăng trưởng theo thời gian. Rủi ro:")
    print("   - file quá lớn sẽ trở thành chi phí prompt ẩn")
    print("   - lưu sai fact (false positive) rất khó sửa sau này")
    print("   → Cần confidence threshold và memory decay để kiểm soát.")


if __name__ == "__main__":
    main()
