"""Sage-Interaction's handoff, which is MiniCPM-o's with `<|delegate|>` for the action of the unit: the span is
not spoken, it is the task the call is asked, and a result is the tool turn the checkpoint was trained on."""

import json

import pytest
import torch

from support.minicpm_o import DELEGATE, make
from trio_engine.models.minicpm_o import call as line
from trio_engine.models.minicpm_o.backend import Backend, content_of
from trio_engine.models.minicpm_o.layout import Tasks, Unit, query_of, tool_turn
from trio_engine.models.minicpm_o.layout import Tokens as T


def tokens() -> T:
    return T(*range(100, 110), delegate=DELEGATE)


def test_the_checkpoint_names_the_action_token_and_no_end_of_its_own(tmp_path):
    make(tmp_path, sage=True)
    t = T.of(tmp_path)
    assert t.delegate == DELEGATE and t.delegate_end is None and t.backend is None


def test_a_query_span_is_the_query_and_any_other_text_is_itself():
    assert query_of('{"query":"weather in Singapore"}') == "weather in Singapore"
    assert query_of("look up the weather") == "look up the weather"
    assert query_of('{"query":"weather","extra":1}') == '{"query":"weather","extra":1}'


def test_a_delegate_action_is_the_text_until_the_units_terminator_and_is_not_spoken():
    """`<|delegate|>` opens a task, the unit's terminator closes it, and none of the span is spoken.  As the
    action, the first token, the payload is the unit's text and the turn ends with the unit."""
    t = tokens()
    tasks = Tasks(t)
    said = [t.speak, 5, DELEGATE, 6, 7, t.chunk_eos, t.unit_end, t.unit, t.listen]
    read = [tasks.read(x) for x in said]
    assert [heard for heard, _ in read] == [True, True, False, False, False, True, True, True, True]
    assert [task for _, task in read if task is not None] == [[6, 7]]

    unit = Unit()
    assert unit.say(DELEGATE, t) == (False, False) and unit.handing and unit.text == []
    assert unit.say(6, t) == (False, False) and unit.text == [6]
    over, turn_over = unit.say(t.chunk_eos, t)
    assert (over, turn_over) == (True, True) and unit.ended
    assert unit.gives(t.chunk_eos, turn_over, t) == (None, True) and not unit.handing

    # Inside the text, after the model has begun to speak: what came before the task is spoken, the task is not,
    # and the next unit is.
    unit = Unit()
    unit.say(t.speak, t)
    unit.say(5, t)
    unit.say(DELEGATE, t)
    unit.say(6, t)
    over, turn_over = unit.say(t.chunk_eos, t)
    assert unit.gives(t.chunk_eos, turn_over, t) == ([0], False) and not unit.handing
    unit.text = [8, 9]
    assert unit.spoken(t) == ([0, 1], False)


def test_a_span_that_is_a_query_is_asked_as_that_query():
    t = tokens()
    delegating = object.__new__(line.Delegating)
    delegating.omni = type("O", (), {"tokens": t})()
    delegating._tokenizer = type("K", (), {"decode": staticmethod(lambda ids: '{"query": "the weather"}')})()
    heard, done = delegating.tasks()([DELEGATE, 6, 7, t.chunk_eos])
    assert heard == [t.chunk_eos] and done == ["the weather"]


def test_a_result_is_the_tool_turn_the_checkpoint_was_trained_on(tmp_path):
    """The string the model reads is the demo's tool event, and nothing else: the same characters, in the same
    order."""
    envelope = (
        "<|im_start|>tool\n"
        '{"type":"delegate_result","task_id":"call_1_1","status":"ok","query":"the weather",'
        '"content":"It is sunny."}<|im_end|>'
    )
    assert tool_turn("It is sunny.", query="the weather", task_id="call_1_1") == envelope
    make(tmp_path, sage=True)
    encoded = []

    def encode(text: str) -> list[int]:
        encoded.append(text)
        return [len(text)]

    delegating = object.__new__(line.Delegating)
    delegating.omni = type("O", (), {"tokens": T.of(tmp_path)})()
    delegating.path = tmp_path
    delegating._tokenizer = type("K", (), {"encode": staticmethod(encode)})()
    delegating.most = 256
    delegating._vectors = lambda ids: bytes(ids)
    assert delegating.told("It is sunny.", query="the weather", task_id="call_1_1") == bytes([len(envelope)])
    assert encoded == [envelope]


def test_a_result_with_nothing_to_say_is_refused(tmp_path):
    make(tmp_path, sage=True)
    delegating = object.__new__(line.Delegating)
    delegating.omni = type("O", (), {"tokens": T.of(tmp_path)})()
    delegating.path = tmp_path
    delegating._tokenizer = type("K", (), {})()
    delegating.most = 256
    with pytest.raises(ValueError, match="empty"):
        delegating.told("  <|delegate|>  ")


def test_remember_is_refused_for_a_checkpoint_that_keeps_no_memory(tmp_path):
    from trio_engine import assembly

    make(tmp_path, sage=True)
    with pytest.raises(ValueError, match="--remember"):
        assembly.minicpm_o(str(tmp_path), dtype=torch.float32, sessions=1, remember=60)


def test_a_backend_reply_is_its_content_and_a_plain_reply_is_itself():
    assert content_of({"choices": [{"message": {"content": '{"content":"It is sunny."}'}}]}) == "It is sunny."
    assert content_of({"choices": [{"message": {"content": "It is sunny."}}]}) == "It is sunny."


def test_the_backend_asks_one_completion_and_gives_the_reply_back(tmp_path):
    """`--delegate` is one chat completion.  The user message is the task, and the reply is what the call is
    told.  A mock stands where the URL would."""
    seen = {}

    def post(url, body, headers, timeout):
        seen.update(url=url, body=body, headers=headers, timeout=timeout)
        return {"choices": [{"message": {"content": "It is sunny."}}]}

    cfg = {"backend_base_url": "http://backend.test/v1", "backend_model_name": "mock"}
    (tmp_path / "backend.json").write_text(json.dumps(cfg))
    backend = Backend(str(tmp_path / "backend.json"), post=post)
    assert backend.complete("call_1_1", "the weather") == "It is sunny."
    assert seen["url"] == "http://backend.test/v1/chat/completions"
    assert seen["body"]["model"] == "mock"
    assert json.loads(seen["body"]["messages"][0]["content"]) == {
        "type": "delegate",
        "task_id": "call_1_1",
        "query": "the weather",
    }
    assert "Authorization" not in seen["headers"]
