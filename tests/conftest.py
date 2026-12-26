from datetime import date

import pytest

from botcheckup import _rules


@pytest.fixture(autouse=True)
def no_usage_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests run the command many times. That isn't use."""
    monkeypatch.setenv("DO_NOT_TRACK", "1")


@pytest.fixture(autouse=True)
def no_check_stops_halfway(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rules, "STOP_AT_A_MISTAKE", True)


@pytest.fixture
def today(monkeypatch: pytest.MonkeyPatch) -> None:
    """The day the list of models was read."""

    class Day(date):
        @classmethod
        def today(cls) -> date:
            return date(2026, 12, 24)

    monkeypatch.setattr(_rules, "date", Day)
