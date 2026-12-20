import json
import os
import tempfile

# Must be set before the app is imported: tests run fully offline into a temp outbox.
_tmp = tempfile.mkdtemp()
os.environ["LLM_API_KEY"] = ""
os.environ["QDRANT_URL"] = ""
os.environ["OUTBOX_FILE"] = os.path.join(_tmp, "messages.jsonl")
os.environ["RATE_LIMIT_PER_MIN"] = "1000"
os.environ.pop("ADMIN_TOKEN", None)

import pytest
from fastapi.testclient import TestClient

from app.main import app


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        ev = lines[0].removeprefix("event: ")
        data = json.loads(lines[1].removeprefix("data: "))
        events.append((ev, data))
    return events


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def outbox():
    path = os.environ["OUTBOX_FILE"]
    if os.path.exists(path):
        os.remove(path)
    return path
