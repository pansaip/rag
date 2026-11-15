"""Generate the real LLM Wiki retrieval baseline over the committed Thai fixture.

This is a *tool* (not a unit test): it boots the actual local API in-process on
a loopback port, uploads the committed Thai fixture PDF, then runs the read-only
collector against it. It uses the real embeddings endpoint (needed for the vector
half of ``POST /search``) but makes **no LLM / chat request** and keeps no Qdrant
client, so the trace is content-free and reproducible.

Network access to the configured embeddings endpoint is required. Run from the
repository root (imports the ``wiki`` package):

    .\\wiki\\.venv\\Scripts\\python.exe -m wiki.evaluation.run_baseline

By default it writes the trace and reports under ``wiki/evaluation/
real_retrieval_baseline/`` (committed so a fresh clone can be checked without
re-running). Re-run after a change to the fixture or retrieval to refresh it.
"""

from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Point all local storage at a temp dir BEFORE importing server/store.
_TEMP_DATA = Path(tempfile.mkdtemp(prefix="wiki_baseline_"))
os.environ["WIKI_DATA_DIR"] = str(_TEMP_DATA)

try:
    from .collect_retrieval import collect_baselines, write_baselines
    from .evaluator import load_dataset
except (ImportError, ValueError):
    from collect_retrieval import collect_baselines, write_baselines
    from evaluator import load_dataset  # type: ignore

DEFAULT_DATASET = ROOT / "wiki" / "evaluation" / "thai_dataset.json"
DEFAULT_OUTPUT = ROOT / "wiki" / "evaluation" / "real_retrieval_baseline"
HEALTH_TIMEOUT_SECONDS = 60.0


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _wait_health(base_url: str, deadline: float) -> None:
    import json

    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3) as response:
                if json.loads(response.read().decode("utf-8")).get("status") == "ok":
                    return
        except (OSError, ValueError):
            pass
        time.sleep(0.25)
    raise RuntimeError("API did not become healthy in time")


def _upload(client_url: str, pdf_path: Path) -> str:
    """Upload the fixture via the real multipart endpoint; return the document id."""
    import json
    import uuid

    boundary = uuid.uuid4().hex
    filename = pdf_path.name
    body = b"".join(
        (
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode(),
            b"Content-Type: application/pdf\r\n\r\n",
            pdf_path.read_bytes(),
            f"\r\n--{boundary}--\r\n".encode(),
        )
    )
    request = urllib.request.Request(
        f"{client_url}/documents",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload["document_id"]


def main() -> int:
    import uvicorn

    # Real endpoint config for embeddings (and, if present, LLM) comes from wiki/.env.
    load_dotenv(ROOT / "wiki" / ".env", override=False)

    dataset = load_dataset(DEFAULT_DATASET)
    fixture_rel = dataset.get("document_fixture")
    if not fixture_rel:
        print("Dataset has no document_fixture; nothing to run.", file=sys.stderr)
        return 2
    fixture_path = (ROOT / fixture_rel).resolve()
    if not fixture_path.is_file():
        print(f"Fixture not found: {fixture_path}", file=sys.stderr)
        return 2

    from wiki import server

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning")
    http_server = uvicorn.Server(config)
    thread = threading.Thread(target=http_server.run, daemon=True)
    thread.start()
    try:
        _wait_health(base_url, time.time() + HEALTH_TIMEOUT_SECONDS)
        document_id = _upload(base_url, fixture_path)
        print(f"Uploaded fixture as document {document_id}")

        collection = collect_baselines(dataset, base_url=base_url, document_id=document_id)
        write_baselines(dataset, collection, DEFAULT_OUTPUT)
        coverage = collection["coverage"]
        print(
            f"Collected {coverage['search_succeeded']}/{coverage['dataset_cases']} search cases "
            f"({coverage['search_failed']} failed)."
        )
        print(f"Wrote trace and reports under {DEFAULT_OUTPUT}")
        return 0
    finally:
        http_server.should_exit = True
        thread.join(timeout=10)
    # temp data dir is left in place for debugging; it is outside the repo.


if __name__ == "__main__":
    raise SystemExit(main())
