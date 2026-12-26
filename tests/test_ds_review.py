import io
import json

import pytest

from scripts import ds_review


def respond(monkeypatch, result, reason="stop"):
    def send(request, timeout):
        assert json.loads(request.data)["model"] == "deepseek-flash"
        begin, patch, end = json.loads(request.data)["messages"][-1]["content"].splitlines()
        assert patch == "patch"
        assert begin.startswith("BEGIN ") and end == "END " + begin[6:]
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


def test_attributes_cannot_hide_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git = ds_review.subprocess.check_call
    git(["git", "init", "-q"])
    git(["git", "config", "user.name", "test"])
    git(["git", "config", "user.email", "test@example.org"])
    git(["git", "commit", "--allow-empty", "-qm", "base"])
    (tmp_path / ".gitattributes").write_text("*.py -diff\n")
    (tmp_path / "code.py").write_text("hidden = True\n")
    git(["git", "add", "."])
    git(["git", "commit", "-qm", "change"])
    monkeypatch.setattr(ds_review, "review", lambda diff, key: [] if "+hidden = True" in diff else ["missing"])
    assert ds_review.main("HEAD~1", "HEAD") == 0


@pytest.mark.parametrize("patch", [b"data\x00", b"new file mode 160000\n", b"index a..b 160000\n"])
def test_unreviewable_changes_fail(monkeypatch, patch):
    monkeypatch.setattr(ds_review.subprocess, "check_output", lambda args: patch)
    monkeypatch.setattr(ds_review, "review", lambda diff, key: [])
    with pytest.raises(ValueError):
        ds_review.main("base", "head")
