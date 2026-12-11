"""Error handling and sanity tests for the replay CLI (run: python -m pytest -q)."""
import pytest

from src.predict import InputError, main, parse_moment, predict


@pytest.mark.parametrize("date, time, msg", [
    ("2026/11/28", "21:15", "date must look like"),
    ("not-a-date", "21:15", "date must look like"),
    ("2026-11-28", "9pm", "time must look like"),
    ("2026-11-28", "25:00", "time must look like"),
    ("2026-11-28", "03:00", "outside the supported window"),
    ("2020-01-01", "12:00", "no data for"),
    ("2026-07-25", "12:00", "no northbound"),  # planned shutdown
])
def test_bad_requests_are_rejected(date, time, msg):
    with pytest.raises(InputError, match=msg):
        predict(date, time)


def test_after_midnight_belongs_to_previous_service_day():
    day, minute = parse_moment("2026-11-29", "00:15")
    assert str(day.date()) == "2026-11-28" and minute == 24 * 60 + 15


def test_valid_prediction_is_sane():
    r = predict("2026-11-28", "21:15")
    assert 1.5 < r["predicted_min"] < 60          # at least the ~4.5-min ride, well under an hour
    assert r["upper90_min"] >= r["predicted_min"]


def test_cli_exit_codes(capsys):
    assert main(["2026-11-28", "21:15"]) == 0
    assert main(["2026-11-28", "nope"]) == 2
    assert "time must look like" in capsys.readouterr().err
