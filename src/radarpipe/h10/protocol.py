"""Giải mã (và mã hoá lại, cho simulator/test) các gói BLE của Polar H10.

Toàn bộ module chỉ làm việc với bytes -> không import bleak, nên chạy/kiểm thử
được offline khi không có thiết bị.

Copied on 2026-10-14 from H10Polar/h10/protocol.py (sha256 f84b207a...). Only the Heart Rate part is kept: the PMD
part (ECG and accelerometer frames, PMD control) was removed the same day, since this package takes the heart rate
only and nothing called it.
"""

# ------------------------------------------------------------ Heart Rate


def parse_hr(data: bytes):
    """Trả về (hr_bpm, contact, [rr_ms, ...]) theo spec Heart Rate Measurement."""
    if not data:
        raise ValueError("gói HR rỗng")
    flags = data[0]
    i = 1
    if flags & 0x01:  # HR 16-bit
        hr = int.from_bytes(data[i:i + 2], "little")
        i += 2
    else:
        hr = data[i]
        i += 1

    if flags & 0x04:  # sensor contact supported
        contact = "yes" if (flags & 0x02) else "no"
    else:
        contact = "n/a"

    if flags & 0x08:  # energy expended
        i += 2

    rr = []
    if flags & 0x10:  # RR intervals, đơn vị 1/1024 s
        while i + 2 <= len(data):
            rr.append(int.from_bytes(data[i:i + 2], "little") * 1000.0 / 1024.0)
            i += 2
    return hr, contact, rr


def encode_hr(hr: int, rr_ms=(), contact: str = "yes") -> bytes:
    """Ngược của `parse_hr` - dùng cho simulator và test round-trip."""
    flags = 0x00
    if hr > 255:
        flags |= 0x01
    if contact != "n/a":
        flags |= 0x04
        if contact == "yes":
            flags |= 0x02
    if rr_ms:
        flags |= 0x10
    out = bytearray([flags])
    out += (hr.to_bytes(2, "little") if flags & 0x01 else bytes([hr]))
    for v in rr_ms:
        out += int(round(v * 1024.0 / 1000.0)).to_bytes(2, "little")
    return bytes(out)
