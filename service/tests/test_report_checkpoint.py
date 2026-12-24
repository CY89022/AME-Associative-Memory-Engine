import json
from pathlib import Path

from scripts.acceptance_benchmark import write_report


def test_checkpoint_retries_replace_without_truncating_prior_file(tmp_path, monkeypatch):
    target = tmp_path / "report.json"
    target.write_text('{"old":true}', encoding="utf-8")
    original = Path.replace
    attempts = []

    def replace(path, destination):
        attempts.append(1)
        if len(attempts) == 1:
            assert json.loads(target.read_text("utf-8")) == {"old": True}
            raise OSError(22, "transient Windows file lock")
        return original(path, destination)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr("scripts.acceptance_benchmark.time.sleep", lambda _: None)
    write_report(target, {"new": True})
    assert json.loads(target.read_text("utf-8")) == {"new": True}
    assert len(attempts) == 2
