from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from vi_text import normalize_text


_RECALL_REQUEST = re.compile(
    r"\?|(?:^|\b)(?:nhắc lại|nhớ lại|nhớ được|cho (?:mình|tôi|tớ) biết|"
    r"là ai|là gì|tên gì|ở đâu|làm nghề gì|nuôi (?:gì|con gì)|tóm tắt(?:\s+ngắn)?\s+về (?:mình|tôi|tớ|em))\b"
)
_RECALL_FIELDS = {
    "name": r"\btên\b|\blà ai\b|\b(?:biết|nhớ)\s+(?:mình|tôi|tớ|em)\s+là",
    "location": r"\b(?:ở đâu|sống|nơi ở|chỗ ở|địa chỉ|cư trú|còn ở|đang ở)\b",
    "profession": r"\b(?:nghề|công việc|làm gì|làm công việc gì)\b",
    "response_style": r"\b(?:trả lời|giải thích|phản hồi|phong cách)\b",
    "interests": r"\b(?:mối quan tâm|sở thích|(?:mình|tôi|tớ|em)\s+thích gì|quan tâm (?:đến )?gì)\b",
    "favorite_drink": r"\b(?:đồ uống|thức uống|uống gì)\b",
    "favorite_food": r"\b(?:món ăn|ăn gì|món gì)\b",
    "pet": r"\b(?:nuôi|thú cưng|vật nuôi)\b",
}

@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """An offline agent with conversation history held in RAM."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._sessions_by_thread: dict[str, set[str]] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Respond using only the conversation for this user and thread."""

        # Encode the pair without collisions, even when IDs contain separators.
        session_id = json.dumps((user_id, thread_id), ensure_ascii=False)
        result = self._reply_offline(session_id, message)
        self._sessions_by_thread.setdefault(thread_id, set()).add(session_id)
        return result

    def token_usage(self, thread_id: str) -> int:
        return sum(
            self.sessions[key].token_usage for key in self._sessions_by_thread.get(thread_id, ())
        )

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(
            self.sessions[key].prompt_tokens_processed
            for key in self._sessions_by_thread.get(thread_id, ())
        )

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Process one offline turn. The thread ID here is scoped to a user."""

        session = self.sessions.setdefault(thread_id, SessionState())
        user_tokens = estimate_tokens(message)
        # All past user and assistant messages are included in the next prompt.
        prompt_tokens = session.token_usage + user_tokens
        response = _offline_response(session.messages, message)

        session.messages.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": response},
        ])
        session.token_usage += user_tokens + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response}

    def _maybe_build_langchain_agent(self):
        """Optional live mode."""

        raise NotImplementedError


def _offline_response(
    history: list[dict[str, str]],
    message: str,
    *,
    summary_facts: dict[str, str] | None = None,
    profile_facts: dict[str, str] | None = None,
) -> str:
    query = normalize_text(message).casefold()
    if not _RECALL_REQUEST.search(query):
        return "Mình đã ghi nhận."

    fields = [field for field, pattern in _RECALL_FIELDS.items() if re.search(pattern, query)]
    if not fields:
        return "Mình chưa rõ bạn muốn mình nhắc lại thông tin nào."

    facts = dict(summary_facts or {})
    for turn in history:
        if turn["role"] == "user":
            facts.update(extract_profile_updates(turn["content"]))
    facts.update(extract_profile_updates(message))
    if profile_facts:
        facts.update(profile_facts)

    recalled = [f"{PROFILE_FIELDS[field]}: {facts[field]}" for field in fields if field in facts]
    if recalled:
        return ". ".join(recalled) + "."
    return "Mình chưa có thông tin đó trong cuộc trò chuyện này."
