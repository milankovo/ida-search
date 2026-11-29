import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

import fake_ida

# Must happen before anything imports ``plugin`` or ``ask_form``, which pull in
# ``idaapi`` at module scope.
fake_ida.install()


@pytest.fixture
def ida():
    """A fresh, empty fake IDA database for one test."""
    database = fake_ida.reset()
    yield database
    fake_ida.reset()
