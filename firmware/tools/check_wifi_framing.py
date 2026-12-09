"""Offline framing checks for the Python receiver; no socket or device access."""

import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repos/beni-control/src"))
from beni_control import ucp


def verify(data):
    packets, tail = ucp.split_packets(data)
    offset = 0
    for packet in packets:
        if packet.offset != offset or packet.header.length != ucp.HEADER_LEN + len(packet.payload):
            raise AssertionError("inconsistent packet boundary")
        end = offset + packet.header.length
        if data[offset:end] != packet.raw:
            raise AssertionError("decoded bytes do not round-trip")
        offset = end
    if tail != data[offset:]:
        raise AssertionError("trailing bytes were lost")
    return len(packets), len(tail)


def main():
    rng = random.Random(20261119)
    results = Counter()
    for iteration in range(10000):
        parts = []
        for sequence in range(1 + iteration % 4):
            payload = rng.randbytes(rng.randrange(65))
            header = ucp.pack_header(0, 0, sequence, ucp.HEADER_LEN + len(payload), iteration)
            parts.append(header + payload)
        complete = b"".join(parts)
        if verify(complete) != (len(parts), 0):
            raise AssertionError("complete fixture rejected")
        last_size = rng.randrange(1, len(parts[-1]))
        truncated = b"".join(parts[:-1]) + parts[-1][:last_size]
        if verify(truncated) != (len(parts) - 1, last_size):
            raise AssertionError("incomplete final packet was not preserved")
        changed = bytearray(complete)
        changed[rng.randrange(len(changed))] ^= 1 << rng.randrange(8)
        for data in (bytes(changed), rng.randbytes(rng.randrange(257))):
            count, trailing = verify(data)
            results["partial" if count and trailing else "decoded" if count else "no packet"] += 1
    print("10000 intact, 10000 truncated, 20000 mutation/noise cases:", dict(results))


if __name__ == "__main__":
    main()
