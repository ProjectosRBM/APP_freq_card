"""Reference parser for the Bluetooth Heart Rate Measurement characteristic.

The on-device parser lives in the Flutter app. This module is the Python
twin used by tests and by the shared fixture vectors. Both follow the
Bluetooth SIG Heart Rate Service specification for characteristic 0x2A37.

Multi-octet fields are little-endian. RR intervals are uint16 values in
units of 1/1024 second.
"""

from __future__ import annotations

from dataclasses import dataclass, field


ERROR_EMPTY = "empty"
ERROR_TRUNCATED_HR = "truncated_hr"
ERROR_TRUNCATED_ENERGY = "truncated_energy"
ERROR_MISSING_RR = "missing_rr"
ERROR_TRUNCATED_RR = "truncated_rr"
ERROR_TRAILING = "trailing_bytes"

CONTACT_NOT_SUPPORTED = "not_supported"
CONTACT_NOT_DETECTED = "not_detected"
CONTACT_DETECTED = "detected"


@dataclass
class HeartRateMeasurement:
    bpm: int
    hr_format: str
    sensor_contact: str
    energy_expended_kj: int | None = None
    rr_seconds: list[float] = field(default_factory=list)


@dataclass
class ParseOutcome:
    ok: bool
    error: str | None = None
    measurement: HeartRateMeasurement | None = None


def _u16(data: list[int] | bytes, index: int) -> int:
    return int(data[index]) | (int(data[index + 1]) << 8)


def parse_heart_rate_measurement(data: list[int] | bytes) -> ParseOutcome:
    """Parse one 0x2A37 notification payload.

    Returns a result instead of raising so callers can drop a bad packet
    and keep the session alive.
    """
    raw = [int(b) & 0xFF for b in data]
    if not raw:
        return ParseOutcome(ok=False, error=ERROR_EMPTY)

    flags = raw[0]
    index = 1
    uint16_hr = bool(flags & 0x01)
    if uint16_hr:
        if index + 1 >= len(raw):
            return ParseOutcome(ok=False, error=ERROR_TRUNCATED_HR)
        bpm = _u16(raw, index)
        index += 2
        hr_format = "uint16"
    else:
        if index >= len(raw):
            return ParseOutcome(ok=False, error=ERROR_TRUNCATED_HR)
        bpm = raw[index]
        index += 1
        hr_format = "uint8"

    # Bit 2: sensor contact feature supported. Bit 1 is meaningful only then.
    if flags & 0x04:
        contact = CONTACT_DETECTED if (flags & 0x02) else CONTACT_NOT_DETECTED
    else:
        contact = CONTACT_NOT_SUPPORTED

    energy: int | None = None
    if flags & 0x08:
        if index + 1 >= len(raw):
            return ParseOutcome(ok=False, error=ERROR_TRUNCATED_ENERGY)
        energy = _u16(raw, index)
        index += 2

    rr: list[float] = []
    if flags & 0x10:
        if index >= len(raw):
            return ParseOutcome(ok=False, error=ERROR_MISSING_RR)
        if (len(raw) - index) % 2 != 0:
            return ParseOutcome(ok=False, error=ERROR_TRUNCATED_RR)
        while index + 1 < len(raw):
            rr.append(_u16(raw, index) / 1024.0)
            index += 2
    elif index != len(raw):
        return ParseOutcome(ok=False, error=ERROR_TRAILING)

    return ParseOutcome(
        ok=True,
        measurement=HeartRateMeasurement(
            bpm=bpm,
            hr_format=hr_format,
            sensor_contact=contact,
            energy_expended_kj=energy,
            rr_seconds=rr,
        ),
    )


def encode_heart_rate_measurement(
    bpm: int,
    rr_seconds: list[float] | None = None,
    energy_expended_kj: int | None = None,
    sensor_contact: str = CONTACT_NOT_SUPPORTED,
    force_uint16: bool = False,
) -> list[int]:
    """Build a 0x2A37 payload. Used by tests and the in-app simulator."""
    if bpm < 0 or bpm > 65535:
        raise ValueError("bpm out of range")
    rr_seconds = list(rr_seconds or [])
    use_uint16 = force_uint16 or bpm > 255
    flags = 0x01 if use_uint16 else 0x00
    if sensor_contact == CONTACT_DETECTED:
        flags |= 0x06
    elif sensor_contact == CONTACT_NOT_DETECTED:
        flags |= 0x04
    elif sensor_contact != CONTACT_NOT_SUPPORTED:
        raise ValueError(f"unknown sensor contact {sensor_contact}")
    if energy_expended_kj is not None:
        flags |= 0x08
    if rr_seconds:
        flags |= 0x10

    out = [flags]
    if use_uint16:
        out.extend((bpm & 0xFF, (bpm >> 8) & 0xFF))
    else:
        out.append(bpm & 0xFF)
    if energy_expended_kj is not None:
        energy = int(energy_expended_kj)
        out.extend((energy & 0xFF, (energy >> 8) & 0xFF))
    for seconds in rr_seconds:
        raw = int(round(float(seconds) * 1024.0))
        raw = max(0, min(65535, raw))
        out.extend((raw & 0xFF, (raw >> 8) & 0xFF))
    return out
