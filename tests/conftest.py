"""Tests run fully offline with the deterministic FakeProvider (no Ollama needed)."""
import os
import shutil
import tempfile

_TMP = tempfile.mkdtemp(prefix="aegis-test-")
os.environ["AEGIS_RUNTIME_DIR"] = _TMP
os.environ["AEGIS_MODEL_PROVIDER"] = "fake"

import pytest  # noqa: E402

from app.data.db import init_db  # noqa: E402
from app.models.gateway import ModelGateway, get_gateway, set_gateway  # noqa: E402
from app.models.providers import FakeProvider  # noqa: E402
from app.core.config import get_settings  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def runtime():
    init_db()
    from app.data.ingest import ingest_all
    ingest_all(reset=True)
    yield
    shutil.rmtree(_TMP, ignore_errors=True)


@pytest.fixture
def fake_llm():
    """Install a FakeProvider with a custom responder for one test; restore the default afterwards."""
    original = get_gateway()

    def install(responder):
        provider = FakeProvider(responder)
        set_gateway(ModelGateway(provider, get_settings()))
        return provider

    yield install
    set_gateway(original)
