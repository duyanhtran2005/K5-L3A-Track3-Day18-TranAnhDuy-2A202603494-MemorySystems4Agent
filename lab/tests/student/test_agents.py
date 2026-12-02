from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path) -> LabConfig:
    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "state",
        compact_threshold_tokens=100,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("nam") == ""

    path = store.write_text("nam", "Đồng Hới\nĐồng Hới\n")
    store.write_text("linh", "Tuy Hòa\n")
    assert path.name == "User.md"
    assert path.is_relative_to(store.root_dir.resolve())
    assert store.edit_text("nam", "Đồng Hới", "Vinh")
    assert not store.edit_text("nam", "Hà Tĩnh", "Quy Nhơn")

    restarted = UserProfileStore(store.root_dir)
    assert restarted.read_text("nam") == "Vinh\nĐồng Hới\n"
    assert restarted.file_size("nam") == len("Vinh\nĐồng Hới\n".encode("utf-8"))
    assert restarted.read_text("linh") == "Tuy Hòa\n"


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(
        config.compact_threshold_tokens,
        config.compact_keep_messages,
    )
    manager.append("other-thread", "user", "Hội thoại độc lập.")
    manager.append("history", "user", "Tôi tên là Vân Chi.")
    recent = []
    for index in range(6):
        message = {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"Lượt {index}. " + "Thông tin kỹ thuật dùng để thử ngữ cảnh dài. " * 25,
        }
        recent.append(message)
        manager.append("history", message["role"], message["content"])

    context = manager.context("history")
    assert context["compactions"] >= 2
    assert "Vân Chi" in context["summary"]
    assert context["messages"] == recent[-config.compact_keep_messages:]
    assert manager.compaction_count("other-thread") == 0
    assert manager.context("other-thread")["messages"] == [
        {"role": "user", "content": "Hội thoại độc lập."}
    ]


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        agent.reply("van", "learn", "Tôi tên là Vân Chi. Tôi đang sống ở Đồng Hới.")
        agent.reply("van", "learn", "Tôi đã chuyển từ Đồng Hới sang Tuy Hòa.")

    question = "Mình tên gì và hiện đang ở đâu?"
    same_thread = baseline.reply("van", "learn", question)["response"]
    new_thread = baseline.reply("van", "recall", question)["response"]
    assert "Vân Chi" in same_thread and "Tuy Hòa" in same_thread
    assert "Vân Chi" not in new_thread and "Tuy Hòa" not in new_thread

    advanced.reply("van", "learn", "Mình đang sống ở Đồng Hới phải không?")
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("van", "recall", question)["response"]
    other_user = restarted.reply("other", "recall", question)["response"]
    assert "Vân Chi" in answer and "Tuy Hòa" in answer
    assert "Đồng Hới" not in answer
    assert "Vân Chi" not in other_user and "Tuy Hòa" not in other_user

    profile = restarted.profile_store.read_text("van")
    assert "Tuy Hòa" in profile and "Đồng Hới" not in profile


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(24):
        message = f"Lượt {index}. " + "Đo tải prompt khi hội thoại có nhiều phần giải thích dài. " * 16
        baseline.reply("reader", "long-thread", message)
        advanced.reply("reader", "long-thread", message)

    assert baseline.token_usage("long-thread") == advanced.token_usage("long-thread") > 0
    assert baseline.compaction_count("long-thread") == 0
    assert advanced.compaction_count("long-thread") > 0
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")


@pytest.mark.parametrize(
    ("message", "expected_location", "rejected_location"),
    [
        ("Tôi đã chuyển đến Cần Thơ.", "Cần Thơ", "Huế"),
        ("Tôi đang ở Hà Nội vài hôm để thăm bạn", "Huế", "Hà Nội"),
        ("Tôi đang sống ở Đà Nẵng à", "Huế", "Đà Nẵng"),
    ],
    ids=["relocation", "temporary-visit", "question-without-mark"],
)
def test_residence_updates_outside_dataset(
    tmp_path: Path, message: str, expected_location: str, rejected_location: str
) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("reader", "learn", "Tôi đang sống ở Huế.")
    before = advanced.profile_store.read_text("reader")

    advanced.reply("reader", "learn", message)

    restarted = AdvancedAgent(config, force_offline=True)
    profile = restarted.profile_store.read_text("reader")
    answer = restarted.reply("reader", "recall", "Hiện tại mình ở đâu?")["response"]
    assert expected_location in profile and rejected_location not in profile
    if expected_location == "Huế":
        assert profile == before
    assert expected_location in answer and rejected_location not in answer


def test_residence_updates_in_same_conversation(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("reader", "learn", "Tôi đang sống ở Huế.")
    initial_profile = advanced.profile_store.read_text("reader")
    assert "Huế" in initial_profile

    advanced.reply("reader", "learn", "Tôi đang ở Hà Nội vài hôm để thăm bạn.")
    assert advanced.profile_store.read_text("reader") == initial_profile

    advanced.reply("reader", "learn", "Tôi đang sống ở Đà Nẵng à")
    assert advanced.profile_store.read_text("reader") == initial_profile

    advanced.reply("reader", "learn", "Tôi đã chuyển đến Cần Thơ.")
    restarted = AdvancedAgent(config, force_offline=True)
    profile = restarted.profile_store.read_text("reader")
    answer = restarted.reply("reader", "recall", "Hiện tại mình ở đâu?")["response"]
    assert "Cần Thơ" in profile and "Huế" not in profile
    assert "Cần Thơ" in answer and "Huế" not in answer
