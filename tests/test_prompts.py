from prompts import FEW_SHOT, SYSTEM_PROMPT_TEMPLATE, build_messages, postprocess, render_system_prompt


def test_spec_prompt_is_embedded_verbatim():
    for fragment in ("You are an invisible OS-level voice-to-text and command execution engine.",
                     "**Rule 1:** Output ONLY the exact final text to be typed.",
                     "**Rule 2 (Edit Mode):** If {{selected_text}} is non-empty",
                     "**Rule 3 (Command Mode):**",
                     "('meet at 3—actually 4 PM' -> 'meet at 4 PM')"):
        assert fragment in SYSTEM_PROMPT_TEMPLATE


def test_render_substitutes_all_placeholders():
    p = render_system_prompt("Slack | #general")
    assert "{{" not in p
    assert "(Slack | #general)" in p
    assert "Chat app" in p  # app style hint


def test_unknown_app_gets_neutral_wording():
    assert "an unknown application" in render_system_prompt("")


def test_messages_shape_and_cached_prefix_is_stable():
    a = build_messages("hello", "Gmail", "", "dictate")
    b = build_messages("bye", "Gmail", "some text", "dictate")
    assert a[0]["role"] == "system" and a[-1]["role"] == "user"
    assert a[:-1] == b[:-1], "system prompt + few-shots must be identical for prefix caching"
    assert len(a) == 2 + len(FEW_SHOT)
    assert "<selected_text>some text</selected_text>" in b[-1]["content"]


def test_selected_text_is_truncated():
    msgs = build_messages("fix", "Word", "§" * 50_000, "dictate", max_selected_chars=100)
    assert msgs[-1]["content"].count("§") == 100


def test_conversation_mode_uses_spoken_prompt():
    msgs = build_messages("what time is it in Tokyo", mode="conversation")
    assert len(msgs) == 2 and "spoken aloud" in msgs[0]["content"]


def test_postprocess():
    assert postprocess('  "Hello there."  ', "x") == "Hello there."
    assert postprocess("“Hello there.”", "x") == "Hello there."
    assert postprocess('He said "hi" and "bye"', "x") == 'He said "hi" and "bye"'
    assert postprocess("```python\nprint(1)\n```", "write code to print 1") == "print(1)"
    assert postprocess("```\nprint(1)\n```", "put it in a markdown code block").startswith("```")
