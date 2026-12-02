from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import TypedDict

from vi_text import find_known_locations, normalize_text, split_sentences

PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_PLAIN_ID = re.compile(r"[a-z0-9][a-z0-9_-]*")
_RESERVED_ID = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])")
_SUBJECT = r"(?:mình|tôi|tớ|em)"
_CURRENT_PREDICATE = r"(?:đang|hiện|vẫn)\s+(?:ở|sống|làm)"
_CLAUSE_BREAK = re.compile(
    rf"[;,]\s*(?=(?:{_SUBJECT}|giờ|hiện tại|nhưng|còn|nghề|tên\s+{_SUBJECT}|{_CURRENT_PREDICATE})\b)"
    rf"|\s+(?:và|nhưng)\s+(?=(?:{_SUBJECT}|{_CURRENT_PREDICATE})\b)"
    rf"|\s+(?=(?:chứ\s+không|giờ\s+{_SUBJECT})\b)",
    re.IGNORECASE,
)
_FACT_PATTERNS = {
    "name": rf"\b{_SUBJECT}\s+tên\s+là\s+|^tên\s+{_SUBJECT}\s+là\s+",
    "location": (
        rf"^(?:(?:giờ|hiện tại)\s+)?{_SUBJECT}\s+"
        r"(?:(?:đã|đang|vẫn|hiện)\s+)*(?:(?:sống|sinh sống|cư trú)\s+(?:ở|tại)\s+|ở\s+)"
        r"|^(?:đang|hiện|vẫn)\s+(?:(?:sống|cư trú)\s+(?:ở|tại)\s+|ở\s+)"
        rf"|^(?:(?:giờ|hiện tại)\s+)?(?:{_SUBJECT}\s+)?(?:đã\s+)?"
        r"chuyển\s+(?:từ\s+.+?\s+(?:sang|đến|tới|về)|sang(?=\s+sống\s+(?:ở|tại)\s)|đến|tới|về)"
        r"\s+(?:sống\s+(?:ở|tại)\s+)?"
    ),
    "profession": (
        rf"(?:\b{_SUBJECT}\s+(?:(?:đang|vẫn|hiện)\s+)*|^(?:đang|vẫn|hiện)\s+)"
        r"(?:làm\s+việc\s+với\s+vai\s+trò\s+|làm(?:\s+nghề)?\s+(?!việc\b))"
        rf"|\bnghề(?:\s+nghiệp)?(?:\s+của\s+{_SUBJECT}|\s+hiện\s+tại)?\s+"
        r"(?:(?:thì|vẫn)\s+)*là\s+"
    ),
    "response_style": (
        rf"\b{_SUBJECT}\s+(?:(?:vẫn\s+)?muốn\s+(?:bạn\s+)?(?:trả lời|câu trả lời|style trả lời)"
        r"|thích\s+(?:cách (?:giải thích|trả lời)|câu trả lời))\s+|\bhãy\s+trả lời\s+"
    ),
    "interests": rf"\b{_SUBJECT}\s+(?:(?:rất\s+)?thích|(?:đang\s+)?quan tâm(?:\s+đến)?)\s+",
    "favorite_drink": r"\bđồ uống yêu thích(?:\s+của\s+\w+)?\s+là\s+",
    "favorite_food": r"\bmón ăn yêu thích(?:\s+của\s+\w+)?\s+là\s+",
    "pet": rf"\b{_SUBJECT}\s+(?:đang\s+)?nuôi\s+",
}
_FACT_PATTERNS = {field: re.compile(pattern, re.IGNORECASE) for field, pattern in _FACT_PATTERNS.items()}
_NOISE = re.compile(
    r"\b(?:nói đùa|câu đùa|đùa thôi|giả sử|ví dụ như|đi họp|để họp|đi công tác|đi du lịch)\b",
    re.IGNORECASE,
)
_RECALL_PROMPT = re.compile(
    rf"(?:^|[,;]\s*)(?:(?:bạn|hãy)\s+)?(?:nhắc lại|nhắc giúp|nhớ lại|"
    rf"tóm tắt(?:\s+ngắn)?\s+về\s+{_SUBJECT})\b",
    re.IGNORECASE,
)
_QUESTION = re.compile(
    r"^(?:gì|đâu|nào|bao nhiêu|(?:con|loại|kiểu|món|thứ) gì)\b"
    r"|\b(?:phải không|đúng không|hay không)$|\s+(?:à|hả|ư)$",
    re.IGNORECASE,
)
_TEMPORARY_LOCATION = re.compile(
    r"\b(?:(?:một|hai|ba|vài|mấy|dăm|[0-9]+)\s+(?:hôm|ngày|đêm|tuần)|"
    r"ngắn ngày|để\s+(?:đi\s+)?thăm|ghé thăm)\b",
    re.IGNORECASE,
)
_PROFESSION_CORRECTION = re.compile(
    rf"\b{_SUBJECT}\s+không còn làm\b.+?\b(?:giờ|hiện tại)\s+"
    rf"(?:{_SUBJECT}\s+)?chuyển sang\s+(?:làm\s+)?([^,;]+)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate one token per four non-padding characters, rounded up."""

    return (len(text.strip()) + 3) // 4


@dataclass
class UserProfileStore:
    """Read and update one UTF-8 Markdown profile per user."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not user_id.strip() or user_id in {".", ".."} or re.search(r"[/\\:\x00-\x1f]", user_id):
            raise ValueError("Invalid profile user ID")

        # Keep common IDs readable while avoiding case aliases on Windows.
        directory = user_id
        if not _PLAIN_ID.fullmatch(user_id) or _RESERVED_ID.fullmatch(user_id):
            directory = "~" + user_id.encode("utf-8").hex()
        root = self.root_dir.resolve()
        path = root / directory / "User.md"
        if path.resolve() != path:
            raise ValueError("Profile path must not redirect")
        return path

    def read_text(self, user_id: str) -> str:
        try:
            return self.path_for(user_id).read_bytes().decode("utf-8")
        except FileNotFoundError:
            return ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(content.encode("utf-8"))
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        try:
            return self.path_for(user_id).stat().st_size
        except FileNotFoundError:
            return 0


def extract_profile_updates(message: str) -> dict[str, str]:
    """Return facts from explicit Vietnamese statements in the message."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if sentence.endswith("?") or _RECALL_PROMPT.search(sentence):
            continue

        for clause in _CLAUSE_BREAK.split(sentence):
            if _NOISE.search(clause):
                continue
            clause = clause.strip(" ,.!;")
            for field, pattern in _FACT_PATTERNS.items():
                match = pattern.search(clause)
                if not match:
                    continue
                value = clause[match.end():].strip(" ,.!;")
                if not value or _QUESTION.search(value):
                    break
                if field == "location":
                    if _TEMPORARY_LOCATION.search(value):
                        break
                    known = find_known_locations(value)
                    if known and known[0][1] == 0:
                        value = known[0][0]
                elif field == "profession":
                    value = re.split(r",|\s+(?:cho|tại)\s+", value, maxsplit=1)[0].strip()
                updates[field] = value
                # In particular, a preference about response style is not an interest.
                break

        correction = _PROFESSION_CORRECTION.search(sentence)
        if correction and not _NOISE.search(correction[1]):
            updates["profession"] = correction[1].strip(" ,.!;")
    return updates


def _merge_summary(previous: str, messages: list[dict[str, str]], max_items: int) -> str:
    facts: dict[str, str] = {}
    notes: dict[str, None] = {}
    for line in previous.splitlines():
        if line.startswith("- "):
            notes[line[2:]] = None
        else:
            field, _, value = line.partition(": ")
            if field in PROFILE_FIELDS:
                facts[field] = value

    for message in messages:
        content = normalize_text(message["content"])
        updates = extract_profile_updates(content) if message["role"] == "user" else {}
        if updates:
            facts.update(updates)
        elif content:
            excerpt = content if len(content) <= 96 else content[:93].rstrip() + "..."
            note = f'{message["role"]}: {excerpt}'
            notes.pop(note, None)
            notes[note] = None

    recent_notes = list(notes)[-max_items:] if max_items > 0 else []
    lines = [f"{field}: {value}" for field, value in facts.items()]
    lines.extend(f"- {note}" for note in recent_notes)
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Keep stable user facts and up to max_items short conversation excerpts."""

    return _merge_summary("", messages, max_items)


class _ThreadMemory(TypedDict):
    messages: list[dict[str, str]]
    summary: str
    compactions: int


@dataclass
class CompactMemoryManager:
    """Preserve recent messages and carry their predecessors in a summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, _ThreadMemory] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        memory = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = memory["messages"]
        messages.append({"role": role, "content": content})

        old_count = len(messages) - self.keep_messages
        if old_count <= 0:
            return
        token_count = estimate_tokens(memory["summary"]) + sum(
            estimate_tokens(message["content"]) for message in messages
        )
        if token_count > self.threshold_tokens:
            memory["summary"] = _merge_summary(memory["summary"], messages[:old_count], max_items=6)
            memory["messages"] = messages[old_count:]
            memory["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        memory = self.state.get(thread_id)
        if memory is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [message.copy() for message in memory["messages"]],
            "summary": memory["summary"],
            "compactions": memory["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        memory = self.state.get(thread_id)
        return memory["compactions"] if memory is not None else 0
