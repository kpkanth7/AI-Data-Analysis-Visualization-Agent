"""Run the React workspace on loopback, optionally with a fresh local owner password."""

import argparse
import hashlib
import hmac
import secrets
from functools import partial
from getpass import getpass
from pathlib import Path

import uvicorn

from core.analysis_workflow import configured_workflow
from core.clef_charts import configured_clef, select_charts
from core.model_settings import configured_model
from core.upload_worker import IsolatedUploadWorker
from portfolio_api import app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--owner", action="store_true", help="Prompt for a fresh disposable owner password.")
    parser.add_argument("--enable-model", action="store_true", help="Allow the configured planner to make model calls.")
    parser.add_argument("--upload-scanner-socket", type=Path, help="Use an isolated upload parser with this local ClamAV socket.")
    parser.add_argument("--upload-parser-image", help="Use this locally built Docker parser image for isolated uploads.")
    clef = parser.add_mutually_exclusive_group()
    clef.add_argument("--enable-clef", action="store_true", help="Require valid Clef Flash credentials.")
    clef.add_argument("--check-clef", action="store_true", help="Make one synthetic Workers AI request, then exit.")
    options = parser.parse_args()
    if bool(options.upload_scanner_socket) != bool(options.upload_parser_image):
        parser.error("Use --upload-scanner-socket and --upload-parser-image together.")
    if options.upload_scanner_socket is not None:
        try:
            app.state.upload_worker = IsolatedUploadWorker(options.upload_scanner_socket, options.upload_parser_image)
        except ValueError as error:
            parser.error(str(error))
    try:
        clef_settings = configured_clef()
    except ValueError as error:
        if options.enable_clef or options.check_clef:
            parser.error(str(error))
    else:
        try:
            if options.check_clef:
                choices = select_charts(clef_settings, {
                    "step_0": {"options": ["bar", "line"], "groups": 12, "time_axis": True,
                               "operation": "sum", "intent": "trend"},
                }, raise_on_error=True)
                choice = choices.get("step_0")
                print(f"Clef Flash responded. Accepted chart: {choice}." if choice else
                      "Clef Flash responded. The local chart rules would handle this choice.")
                return
        except RuntimeError as error:
            parser.error(str(error))
        app.state.chart_selector = partial(select_charts, clef_settings)
    if options.owner:
        password = getpass("Fresh disposable owner password: ")
        if len(password) < 16:
            parser.error("Use a fresh owner password of at least 16 characters.")
        salt = secrets.token_bytes(32)
        expected = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
        del password

        def verify(candidate: str) -> bool:
            value = hashlib.scrypt(candidate.encode(), salt=salt, n=2**14, r=8, p=1)
            return hmac.compare_digest(expected, value)

        app.state.verify_owner = verify
    if options.enable_model:
        try:
            settings = configured_model()
        except ValueError as error:
            parser.error(str(error))
        if settings:
            app.state.workflow_planner = configured_workflow
        else:
            print("Model settings are incomplete or off. Local dataset questions remain available.")
    uvicorn.run(app, host="127.0.0.1", port=options.port)


if __name__ == "__main__":
    main()
