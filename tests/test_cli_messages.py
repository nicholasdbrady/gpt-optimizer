"""Unit tests for the CLI few-shot --messages parser."""

import pytest

from gpt_optimizer.__main__ import _parse_evals, _parse_messages
from gpt_optimizer.models import Role


class TestParseMessages:
    def test_parses_valid_turns(self):
        raw = '[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]'
        msgs = _parse_messages(raw, "messages")
        assert [m.role for m in msgs] == [Role.user, Role.assistant]
        assert [m.content for m in msgs] == ["hi", "hello"]

    def test_role_is_case_insensitive(self):
        msgs = _parse_messages('[{"role":"User","content":"hi"}]', "messages")
        assert msgs[0].role == Role.user

    def test_empty_array_is_allowed(self):
        assert _parse_messages("[]", "messages") == []

    def test_invalid_json_raises(self):
        with pytest.raises(SystemExit):
            _parse_messages("not json", "messages")

    def test_non_array_raises(self):
        with pytest.raises(SystemExit):
            _parse_messages('{"role":"user","content":"hi"}', "messages")

    def test_missing_keys_raise(self):
        with pytest.raises(SystemExit):
            _parse_messages('[{"role":"user"}]', "messages")

    def test_invalid_role_raises(self):
        with pytest.raises(SystemExit):
            _parse_messages('[{"role":"system","content":"x"}]', "messages")


class TestParseEvals:
    def test_parses_valid_cases(self):
        cases = _parse_evals(
            '[{"input":{"question":"hi"},"criteria":["Be accurate"],'
            '"annotations":{"risk":"low"}}]',
            "evals",
        )
        assert cases[0].criteria == ["Be accurate"]
        assert cases[0].input == {"question": "hi"}

    def test_rejects_missing_criteria(self):
        with pytest.raises(SystemExit):
            _parse_evals('[{"input":"hi"}]', "evals")

    def test_rejects_non_array(self):
        with pytest.raises(SystemExit):
            _parse_evals('{"input":"hi","criteria":["x"]}', "evals")
