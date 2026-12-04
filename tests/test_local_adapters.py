import io
import json
import socket
import struct
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import httpx
import pytest

from core import clef_charts, model_settings, upload_intake, upload_worker
from core.comparison import ComparisonError
from scripts.inspect_upload import UPLOAD_ARTIFACTS, write_review


def test_model_settings_support_named_and_compatible_providers(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "off")
    assert model_settings.configured_model("synthetic-legacy-key") is None
    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert model_settings.configured_model() is None
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    openai = model_settings.configured_model()
    assert openai.name == "gpt-6-luna"
    openai_client = model_settings.chat_model(openai, [], 700)
    assert openai_client.reasoning_effort == "none" and openai_client.temperature is None
    monkeypatch.setenv("MODEL_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-key")
    selected = model_settings.configured_model()
    assert selected.name == "deepseek-flash" and selected.base_url == "https://api.deepseek.com"
    client = model_settings.chat_model(selected, [], 700)
    assert client.extra_body == {"max_tokens": 700, "thinking": {"type": "disabled"}}
    monkeypatch.setenv("MODEL_PROVIDER", "compatible")
    monkeypatch.setenv("MODEL_NAME", "tool-calling-model")
    monkeypatch.setenv("MODEL_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("MODEL_BASE_URL", "http://127.0.0.1:8080/v1")
    assert model_settings.configured_model().name == "tool-calling-model"
    monkeypatch.setenv("MODEL_BASE_URL", "http://insecure.example/v1")
    with pytest.raises(ValueError, match="HTTPS"):
        model_settings.configured_model()


def test_clef_requires_scoped_credentials(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    with pytest.raises(ValueError, match="CLOUDFLARE_ACCOUNT_ID"):
        clef_charts.configured_clef()
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "../another-account")
    with pytest.raises(ValueError, match="CLOUDFLARE_ACCOUNT_ID"):
        clef_charts.configured_clef()
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a" * 32)
    with pytest.raises(ValueError, match="CLOUDFLARE_API_TOKEN"):
        clef_charts.configured_clef()
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "synthetic-test-token")
    assert clef_charts.configured_clef().account_id == "a" * 32
    assert "synthetic-test-token" not in repr(clef_charts.configured_clef())


def test_clef_batches_shape_only_and_falls_back(monkeypatch):
    requested = []
    settings = clef_charts.ClefSettings("a" * 32, "synthetic-test-token")

    def post(url, **kwargs):
        requested.append((url, kwargs))
        return httpx.Response(200, request=httpx.Request("POST", url), json={"success": True, "result": {
            "model": "clef-flash", "usage": {"input_tokens": 160, "output_tokens": 0}, "answers": {
                "step_0": {"type": "choice", "choice": "line", "confidence": 0.89,
                           "probabilities": {"bar": 0.04, "line": 0.96}},
                "step_1": {"type": "choice", "choice": "pie", "confidence": 0.99,
                           "probabilities": {"table": 0.0, "bar": 0.01, "pie": 0.99}},
                "step_2": {"type": "choice", "choice": "bar", "confidence": 0.10,
                           "probabilities": {"table": 0.48, "bar": 0.52}},
                "step_3": {"type": "choice", "choice": "table", "confidence": 0.90,
                           "probabilities": {"table": 0.03, "bar": 0.97}},
            },
        }})

    monkeypatch.setattr(clef_charts.httpx, "post", post)
    shapes = {f"step_{index}": {
        "options": options, "groups": 2, "operation": "sum", "time_axis": index == 0,
        "intent": "trend" if index == 0 else None,
    } for index, options in enumerate((["bar", "line"], ["table", "bar"], ["table", "bar"], ["table", "bar"]))}
    assert clef_charts.select_charts(settings, {}) == {}
    assert clef_charts.select_charts(settings, shapes) == {"step_0": "line"}
    url, params = requested[0]
    assert len(requested) == 1
    assert url == f"https://api.cloudflare.com/client/v4/accounts/{settings.account_id}/ai/run/@cf/cloudflare/clef-flash"
    assert params["headers"] == {"Authorization": "Bearer synthetic-test-token"}
    assert not params["follow_redirects"] and not params["trust_env"]
    assert params["json"]["model"] == "clef-flash"
    assert params["json"]["state"] == shapes and params["json"]["questions"].keys() == shapes.keys()
    assert params["json"]["questions"]["step_0"]["type"] == "choice"
    assert params["json"]["questions"]["step_0"]["criteria"].keys() == {"bar", "line"}

    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("Fixture timeout")

    monkeypatch.setattr(clef_charts.httpx, "post", timeout)
    assert clef_charts.select_charts(settings, shapes) == {}


@pytest.mark.parametrize("status,payload", [(403, {}), (429, {}), (503, {}), (200, {"success": False}),
                                           (200, {"success": True, "result": None})])
def test_clef_failed_responses_fall_back_without_exposing_details(monkeypatch, status, payload):
    settings = clef_charts.ClefSettings("a" * 32, "synthetic-test-token")
    monkeypatch.setattr(clef_charts.httpx, "post", lambda url, **kwargs: httpx.Response(
        status, request=httpx.Request("POST", url), json={**payload, "errors": [{"message": settings.api_token}]},
    ))
    shapes = {"step_0": {"options": ["bar", "table"], "groups": 2, "operation": "sum",
                         "time_axis": False, "intent": "comparison"}}
    assert clef_charts.select_charts(settings, shapes) == {}
    with pytest.raises(RuntimeError, match=f"HTTP {status}" if status != 200 else "unreadable") as error:
        clef_charts.select_charts(settings, shapes, raise_on_error=True)
    assert settings.api_token not in str(error.value)


def test_clef_cli_check_is_independent_of_the_primary_model(monkeypatch, capsys):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    from scripts import run_workspace

    settings = clef_charts.ClefSettings("a" * 32, "synthetic-test-token")
    monkeypatch.setattr(run_workspace, "configured_clef", lambda: settings)
    monkeypatch.setattr(run_workspace, "configured_model", lambda: pytest.fail("Primary model was enabled"))
    monkeypatch.setattr(run_workspace.uvicorn, "run", lambda *args, **kwargs: pytest.fail("Server was started"))

    def select(candidate, shapes, *, raise_on_error):
        assert candidate == settings and raise_on_error
        assert shapes["step_0"]["intent"] == "trend"
        return {"step_0": "line"}

    monkeypatch.setattr(run_workspace, "select_charts", select)
    monkeypatch.setattr("sys.argv", ["run_workspace", "--check-clef"])
    run_workspace.main()
    assert capsys.readouterr().out == "Clef Flash responded. Accepted chart: line.\n"


@pytest.mark.parametrize("flag", [[], ["--enable-clef"]])
def test_clef_cli_enables_chart_selection_without_enabling_the_primary_model(monkeypatch, flag):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    from scripts import run_workspace

    settings = clef_charts.ClefSettings("a" * 32, "synthetic-test-token")
    monkeypatch.setattr(run_workspace, "configured_clef", lambda: settings)
    monkeypatch.setattr(run_workspace, "configured_model", lambda: pytest.fail("Primary model was enabled"))
    monkeypatch.setattr(run_workspace.app.state, "chart_selector", None, raising=False)
    monkeypatch.setattr(run_workspace, "select_charts", lambda candidate, shapes: {"step_0": "bar"})
    started = []

    def serve(app, *, host, port):
        started.append((host, port))
        assert app.state.chart_selector.args == (settings,)
        assert app.state.chart_selector({}) == {"step_0": "bar"}

    monkeypatch.setattr(run_workspace.uvicorn, "run", serve)
    monkeypatch.setattr("sys.argv", ["run_workspace", *flag])
    run_workspace.main()
    assert started == [("127.0.0.1", 8000)]


@pytest.mark.parametrize("code, status", [(1, 422), (2, 503)])
def test_upload_scanner_rejects_and_cleans_up(monkeypatch, code, status):
    monkeypatch.setenv("UPLOAD_SCAN_REQUIRED", "true")
    monkeypatch.setattr(upload_intake.shutil, "which", lambda name: "/synthetic/scanner")
    captured = []

    def scan(arguments, **kwargs):
        staged = Path(arguments[-1])
        assert staged.is_file()
        captured.append(staged)
        assert "--official-db-only=yes" in arguments and "--fail-if-cvd-older-than=3" in arguments
        assert f"--tempdir={staged.parent}" in arguments
        assert set(kwargs["env"]) == {"PATH", "LC_ALL", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"}
        return subprocess.CompletedProcess(arguments, code)

    monkeypatch.setattr(upload_intake.subprocess, "run", scan)
    with pytest.raises(ComparisonError) as error:
        upload_intake.prepare_upload(b"amount\n12\n", "test.csv")
    assert error.value.status == status
    assert not captured[0].parent.exists()


def test_required_scanner_unavailable_blocks_parser(monkeypatch):
    monkeypatch.setenv("UPLOAD_SCAN_REQUIRED", "true")
    monkeypatch.setattr(upload_intake.shutil, "which", lambda name: None)
    monkeypatch.setattr(upload_intake.subprocess, "run", lambda *args, **kwargs: pytest.fail("Parser ran before scanning"))

    with pytest.raises(ComparisonError) as error:
        upload_intake.prepare_upload(b"amount\n12\n", "test.csv")
    assert error.value.status == 503


@pytest.mark.parametrize("age_days, verdict, status", [
    (0, b"stream: OK", None), (0, b"stream: fixture FOUND", 422),
    (0, b"stream: fixture ERROR", 503), (4, None, 503),
])
def test_isolated_worker_only_parses_clean_uploads_with_fresh_definitions(monkeypatch, age_days, verdict, status):
    raw = b"amount\n12\n"
    with TemporaryDirectory(prefix="scan-test-", dir="/tmp") as temporary, socket.socket(socket.AF_UNIX) as listener:
        root = Path(temporary)
        scanner = root / "scan.sock"
        listener.bind(str(scanner))
        listener.listen(2)
        listener.settimeout(5)
        commands = []

        def serve():
            started = datetime.now(timezone.utc) - timedelta(days=age_days)
            with listener.accept()[0] as connection, connection.makefile("rb") as received:
                commands.append(received.read(9))
                version = started.strftime("%a %b %d %H:%M:%S %Y")
                connection.sendall(f"ClamAV 1.5.5/28193/{version}\0".encode())
            if verdict is not None:
                with listener.accept()[0] as connection, connection.makefile("rb") as received:
                    commands.append(received.read(10))
                    size, = struct.unpack("!I", received.read(4))
                    commands.append(received.read(size))
                    commands.append(received.read(4))
                    connection.sendall(verdict + b"\0")

        server = Thread(target=serve, daemon=True)
        server.start()
        parsed = []
        monkeypatch.setattr(upload_worker, "_parse_in_docker", lambda image, source, suffix: parsed.append((image, suffix)))
        worker = upload_worker.IsolatedUploadWorker(scanner, "fixture:local")
        file = root / "sample.csv"
        file.write_bytes(raw)
        if status is None:
            worker(file, ".csv")
            assert parsed == [("fixture:local", ".csv")]
        else:
            with pytest.raises(ComparisonError) as error:
                worker(file, ".csv")
            assert error.value.status == status and not parsed
        server.join(5)
        assert not server.is_alive()
    expected = [b"zVERSION\0"]
    if verdict is not None:
        expected += [b"zINSTREAM\0", raw, b"\x00" * 4]
    assert commands == expected


@pytest.mark.parametrize("corruption", ["untrusted-key", "unsafe-dtype", "different-rows", "missing-schema"])
def test_isolated_upload_rejects_inconsistent_artifacts(corruption):
    roots = []

    def worker(source, suffix):
        roots.append(source.parent)
        write_review(source, suffix)
        if corruption == "missing-schema":
            (source.parent / "schema.json").unlink()
            return
        filename, transform = {
            "untrusted-key": ("review.json", lambda payload: {**payload, "id": "fake"}),
            "unsafe-dtype": ("schema.json", lambda payload: {**payload, "dtypes": ["V10000000"]}),
            "different-rows": ("rows.json", lambda payload: [[97]]),
        }[corruption]
        artifact = source.parent / filename
        artifact.write_text(json.dumps(transform(json.loads(artifact.read_text()))))

    with pytest.raises(ComparisonError, match="invalid upload review") as error:
        upload_intake.prepare_upload(b"amount\n12\n", "test.csv", worker=worker)
    assert error.value.status == 503 and not roots[0].exists()


def test_artifact_transport_rejects_oversized_and_trailing_output(tmp_path):
    oversized = io.BytesIO(struct.pack("!I", UPLOAD_ARTIFACTS[0][1] + 1))
    with pytest.raises(ValueError, match="oversized"):
        upload_worker.receive_artifacts(oversized.read, tmp_path)
    assert not list(tmp_path.iterdir())
    extra = io.BytesIO(b"\0" * 12 + b"unexpected")
    with pytest.raises(ValueError, match="Unexpected"):
        upload_worker.receive_artifacts(extra.read, tmp_path)
