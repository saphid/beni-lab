"""Repeatable host-side checks; accepts no device, network, or output target."""

from collections import Counter
from pathlib import Path
from random import Random

from usb_descriptors import describe_block


def classify(data, kind):
    try:
        describe_block(data, kind)
    except ValueError:
        return 'rejected'
    return 'decoded'


def layout(data):
    offset = 0
    records = []
    while offset < len(data):
        size, tag = data[offset:offset + 2]
        if size < 2 or offset + size > len(data):
            raise ValueError('layout requires complete records')
        records.append((tag, size))
        offset += size
    return tuple(records)


def check(seed, kind):
    baseline = describe_block(seed, kind)
    if kind == 2:
        assert sum('  IF ' in line for line in baseline) == 3
        assert sum('    EP ' in line for line in baseline) == 4
    else:
        assert len(baseline) == 1 and 'cap type 0x2' in baseline[0]
    for length in range(len(seed)):
        assert classify(seed[:length], kind) == 'rejected'

    counts = Counter()
    for offset, original in enumerate(seed):
        for delta in range(1, 256):
            sample = seed[:offset] + bytes([original ^ delta]) + seed[offset + 1:]
            counts['one-byte', classify(sample, kind)] += 1

    accepted = Counter()
    rng = Random(20261119 + kind)
    header_size = seed[0]
    for _ in range(10000):
        sample = bytearray(seed)
        for _ in range(rng.randrange(2, 7)):
            start = rng.randrange(header_size, len(sample) + 1)
            stop = min(len(sample), start + rng.randrange(9))
            sample[start:stop] = bytes(rng.randrange(256) for _ in range(rng.randrange(9)))
        sample[2:4] = len(sample).to_bytes(2, 'little')
        outcome = classify(sample, kind)
        counts['splice', outcome] += 1
        if outcome == 'decoded':
            accepted[bytes(sample)] += 1
    groups = Counter()
    header_only = 0
    for sample, repeats in accepted.items():
        if sample == seed:
            group = 'original bytes'
        elif layout(sample) == layout(seed):
            group = 'changed fields, same record layout'
        else:
            group = 'changed record layout'
        groups[group] += repeats
        if len(sample) == sample[0]:
            header_only += repeats
    assert sum(groups.values()) == counts['splice', 'decoded']
    return counts, groups, len(accepted), header_only


if __name__ == '__main__':
    fixture = Path(__file__).resolve().parents[1] / 'evidence/beni-usb-descriptors.txt'
    entries = dict(line.split() for line in fixture.read_text().splitlines())
    for label, kind in [('CONFIG', 2), ('BOS', 15)]:
        seed = bytes.fromhex(entries[label])
        counts, groups, unique, header_only = check(seed, kind)
        print(label, 'prefixes rejected:', len(seed), 'outcomes:', sorted(counts.items()))
        print(label, 'decoded splices:', sorted(groups.items()), 'distinct byte strings:', unique,
              'header only:', header_only)
