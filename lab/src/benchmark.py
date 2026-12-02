from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any
from unicodedata import normalize

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read the UTF-8 JSON list in its original order."""

    with path.open(encoding="utf-8") as source:
        conversations = json.load(source)
    if not isinstance(conversations, list):
        raise ValueError(f"Expected a JSON list of conversations in {path}")
    return conversations


def _matched_fraction(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    normalized_answer = normalize("NFC", answer).casefold()
    matches = sum(
        normalize("NFC", target).casefold() in normalized_answer for target in expected
    )
    return matches / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """Give one point for full recall and half a point for partial recall."""

    fraction = _matched_fraction(answer, expected)
    if fraction == 1.0:
        return 1.0
    return 0.5 if fraction > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Scale the fraction of expected strings found in an answer to 0–5."""

    return 5 * _matched_fraction(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Measure sequential training and recall with one fresh thread per question."""

    user_ids = {conversation["user_id"] for conversation in conversations}
    initial_bytes = sum(agent.memory_file_size(user_id) for user_id in user_ids)
    thread_ids = []
    recalls = []
    qualities = []

    for conversation_index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        training_thread = f"conversation-{conversation_index}"
        thread_ids.append(training_thread)
        for message in conversation["turns"]:
            agent.reply(user_id, training_thread, message)

        for recall_index, item in enumerate(conversation["recall_questions"]):
            recall_thread = f"recall-{conversation_index}-{recall_index}"
            thread_ids.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = item["expected_contains"]
            recalls.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread_id) for thread_id in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids),
        recall_score=mean(recalls) if recalls else 0.0,
        response_quality=mean(qualities) if qualities else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user_id) for user_id in user_ids) - initial_bytes,
        compactions=sum(agent.compaction_count(thread_id) for thread_id in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Render both agent rows with the six benchmark metrics."""

    headers = (
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    )
    values = [
        (
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            row.recall_score,
            row.response_quality,
            row.memory_growth_bytes,
            row.compactions,
        )
        for row in rows
    ]
    return tabulate(values, headers=headers, tablefmt="pipe", floatfmt=".4f")


def main() -> None:
    """Run Standard and Stress offline, each with a clean state directory."""

    root = Path(__file__).resolve().parents[2]
    suites = (
        ("Standard", "conversations.json"),
        ("Long-Context Stress", "advanced_long_context.json"),
    )

    with TemporaryDirectory(prefix="day18-benchmark-") as workspace:
        # load_config creates its state path. Keep that write inside this run.
        previous_state = os.environ.get("LAB_STATE_DIR")
        os.environ["LAB_STATE_DIR"] = workspace
        try:
            config = load_config(root)
        finally:
            if previous_state is None:
                os.environ.pop("LAB_STATE_DIR", None)
            else:
                os.environ["LAB_STATE_DIR"] = previous_state

        for title, filename in suites:
            conversations = load_conversations(config.data_dir / filename)
            turns = sum(len(conversation["turns"]) for conversation in conversations)
            recalls = sum(len(conversation["recall_questions"]) for conversation in conversations)

            with TemporaryDirectory(dir=workspace) as state_dir:
                suite_config = replace(config, state_dir=Path(state_dir))
                baseline = BaselineAgent(suite_config, force_offline=True)
                advanced = AdvancedAgent(suite_config, force_offline=True)
                rows = [
                    run_agent_benchmark("Baseline", baseline, conversations, suite_config),
                    run_agent_benchmark("Advanced", advanced, conversations, suite_config),
                ]

            print(f"## {title}")
            print(f"Conversations {len(conversations)} | Training turns {turns} | Recall questions {recalls}")
            print()
            print(format_rows(rows))
            print()


if __name__ == "__main__":
    main()
