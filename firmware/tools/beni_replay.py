"""Replay saved Beni simulator snapshots as JSONL, without executing commands."""

import argparse
import json
import sys


def unique_fields(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f'duplicate field: {name!r}')
        fields[name] = value
    return fields


def reject_constant(value):
    raise ValueError(f'not a JSON number: {value}')


def replay(stream, output, label):
    count = 0
    for line_number, raw in enumerate(stream, 1):
        try:
            record = raw.decode('utf-8').strip(' \t\r\n')
            snapshot = json.loads(record, object_pairs_hook=unique_fields,
                                  parse_constant=reject_constant)
            if not isinstance(snapshot, dict) or not any(
                key in snapshot for key in ('sensors', 'joint_position', 'joint_velocity')
            ):
                raise ValueError('expected a snapshot with a sensor or joint field')
            for key in ('sensors', 'joint_position', 'joint_velocity', 'requested_command'):
                if snapshot.get(key) is not None and not isinstance(snapshot[key], dict):
                    raise ValueError(f'{key} must be an object or null')
        except (ValueError, RecursionError) as error:
            raise ValueError(f'{label}:{line_number}: {error}') from error
        output.write(f'{{"mode":"replay","line":{line_number},"snapshot":{record}}}\n')
        count += 1
    if not count:
        raise ValueError(f'{label}: empty input')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', nargs='?', default='-', help='UTF-8 JSONL file (default: stdin)')
    args = parser.parse_args()
    try:
        if args.input == '-':
            replay(sys.stdin.buffer, sys.stdout, '<stdin>')
        else:
            with open(args.input, 'rb') as stream:
                replay(stream, sys.stdout, args.input)
    except (ValueError, OSError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
