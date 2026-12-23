import io
import json

import pytest

from scripts import ds_review


def respond(monkeypatch, result, reason="stop"):
    def send(request, timeout):
        assert json.loads(request.data)["model"] == "deepseek-flash"
        assert json.loads(request.data)["messages"][-1]["content"] == "patch"
        choice = {"finish_reason": reason, "message": {"content": json.dumps(result)}}
        return io.BytesIO(json.dumps({"choices": [choice]}).encode())

    monkeypatch.setattr(ds_review, "urlopen", send)


@pytest.mark.parametrize("findings, status", [([], 0), (["a.py:1 bug"], 1)])
def test_review_exit_status(monkeypatch, capsys, findings, status):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    monkeypatch.setattr(ds_review.subprocess, "check_output", lambda args: b"patch")
    respond(monkeypatch, {"findings": findings})
    assert ds_review.main("base", "head") == status
    if findings:
        assert findings[0] in capsys.readouterr().out


@pytest.mark.parametrize("result, reason", [
    ({"findings": []}, "length"),
    ({"findings": "none"}, "stop"),
    ({"findings": [""]}, "stop"),
    ({"findings": [], "error": True}, "stop"),
])
def test_invalid_review_cannot_pass(monkeypatch, result, reason):
    respond(monkeypatch, result, reason)
    with pytest.raises(ValueError):
        ds_review.review("patch", "key")


@pytest.mark.parametrize("diff, key", [("", "key"), pytest.param("x" * 120001, "key", id="oversize"), ("patch", "")])
def test_missing_input_cannot_pass(diff, key):
    with pytest.raises(ValueError):
        ds_review.review(diff, key)
