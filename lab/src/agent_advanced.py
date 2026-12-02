from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from agent_baseline import _offline_response as reply_from_history
from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Recall durable profile facts and use compact memory for each thread."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            # The message being answered must still be present in the prompt.
            keep_messages=max(1, self.config.compact_keep_messages),
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._sessions_by_thread: dict[str, set[str]] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Respond offline and accumulate totals under the public thread ID."""

        session_id = json.dumps((user_id, thread_id), ensure_ascii=False)
        result = self._reply_offline(user_id, session_id, message)
        self._sessions_by_thread.setdefault(thread_id, set()).add(session_id)
        return result

    def token_usage(self, thread_id: str) -> int:
        return sum(
            self.thread_tokens[session_id]
            for session_id in self._sessions_by_thread.get(thread_id, ())
        )

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(
            self.thread_prompt_tokens[session_id]
            for session_id in self._sessions_by_thread.get(thread_id, ())
        )

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(
            self.compact_memory.compaction_count(session_id)
            for session_id in self._sessions_by_thread.get(thread_id, ())
        )

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Run one turn. The internal thread ID includes the user ID."""

        profile = self.profile_store.read_text(user_id)
        updates = extract_profile_updates(message)
        if updates:
            updated = _update_profile(profile, updates)
            if updated != profile:
                self.profile_store.write_text(user_id, updated)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {"response": response}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(thread_id)
        profile_tokens = estimate_tokens(self.profile_store.read_text(user_id))
        summary_tokens = estimate_tokens(context["summary"])
        recent_tokens = sum(estimate_tokens(turn["content"]) for turn in context["messages"])
        return profile_tokens + summary_tokens + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        context = self.compact_memory.context(thread_id)
        profile = self.profile_store.read_text(user_id)
        # Keep earlier free-form profiles readable before adding structured fields.
        profile_facts = extract_profile_updates(profile)
        profile_facts.update(_read_fact_lines(profile))
        return reply_from_history(
            context["messages"][:-1],
            message,
            summary_facts=_read_fact_lines(context["summary"]),
            profile_facts=profile_facts,
        )

    def _maybe_build_langchain_agent(self):
        """Optional live mode."""

        raise NotImplementedError


def _read_fact_lines(markdown: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in markdown.splitlines():
        field, _, value = line.removeprefix("- ").partition(": ")
        if field in PROFILE_FIELDS and value:
            facts[field] = value
    return facts


def _update_profile(markdown: str, updates: dict[str, str]) -> str:
    facts = _read_fact_lines(markdown)
    if all(facts.get(field) == value for field, value in updates.items()):
        return markdown

    remaining = updates.copy()
    lines = []
    for line in markdown.splitlines():
        field, _, _ = line.removeprefix("- ").partition(": ")
        if field not in updates:
            lines.append(line)
        elif field in remaining:
            lines.append(f"- {field}: {remaining.pop(field)}")

    if not lines:
        lines.extend(("# User profile", ""))
    elif remaining and lines[-1] and not lines[-1].startswith("- "):
        lines.append("")
    lines.extend(f"- {field}: {value}" for field, value in remaining.items())
    return "\n".join(lines) + "\n"
