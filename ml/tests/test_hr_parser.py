import json
from pathlib import Path

from ml.common.hr_parser import encode_heart_rate_measurement, parse_heart_rate_measurement

FIXTURE = Path(__file__).parent / "fixtures" / "hr_2a37_vectors.json"


def test_fixture_vectors_match_spec():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert payload["cases"]
    for case in payload["cases"]:
        outcome = parse_heart_rate_measurement(case["bytes"])
        assert outcome.ok is case["ok"], case["name"]
        if not case["ok"]:
            assert outcome.error == case["error"], case["name"]
            continue
        measurement = outcome.measurement
        assert measurement is not None
        assert measurement.bpm == case["bpm"], case["name"]
        assert measurement.hr_format == case["hr_format"]
        assert measurement.sensor_contact == case["sensor_contact"]
        assert measurement.energy_expended_kj == case["energy_expended_kj"]
        assert measurement.rr_seconds == case["rr_seconds"]


def test_encoder_roundtrip_matches_fixture_bytes():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    encoded_cases = {
        "uint8_simple": dict(bpm=72),
        "uint16_hr_300": dict(bpm=300),
        "rr_one_second_and_half": dict(bpm=70, rr_seconds=[1.0, 0.5]),
        "energy_expended": dict(bpm=80, energy_expended_kj=1000),
        "contact_detected": dict(bpm=65, sensor_contact="detected"),
        "contact_not_detected": dict(bpm=65, sensor_contact="not_detected"),
        "all_fields": dict(
            bpm=256,
            rr_seconds=[1.0],
            energy_expended_kj=2,
            sensor_contact="detected",
        ),
        "three_rr": dict(bpm=55, rr_seconds=[800 / 1024, 900 / 1024, 700 / 1024]),
    }
    by_name = {case["name"]: case for case in payload["cases"]}
    for name, kwargs in encoded_cases.items():
        assert encode_heart_rate_measurement(**kwargs) == by_name[name]["bytes"]


def test_dart_fixture_copy_matches_when_present():
    dart_fixture = Path("mobile/test/fixtures/hr_2a37_vectors.json")
    if not dart_fixture.exists():
        return
    assert dart_fixture.read_text(encoding="utf-8") == FIXTURE.read_text(encoding="utf-8")
