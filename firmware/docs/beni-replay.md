# Replay Beni simulator snapshots offline

From the lab root, pass a UTF-8 JSONL file to the Python 3 replay reader:

```sh
python3 -B tools/beni_replay.py snapshots.jsonl
```

Use `-` or omit the filename to read from stdin. The reader writes one JSON object per input line, in file order, without waiting between records. It needs no simulator packages and does not open a socket, contact hardware or execute saved commands.

The outer `mode` is `replay`; `line` is the one-based input line number. The nested `snapshot` is the original JSON object: its `source` is not replaced, `null` stays `null`, and missing fields stay missing. Neither a replay nor a simulated sensor value is a live robot observation.

## Smoke check

This synthetic snapshot needs only Python 3:

```sh
printf '%s\n' '{"source":"simulation","sensors":{"gyro":null}}' | python3 -B tools/beni_replay.py
# {"mode":"replay","line":1,"snapshot":{"source":"simulation","sensors":{"gyro":null}}}
```

To capture two fresh local simulator runs with the lab's existing simulator environment, write each console invocation's single snapshot to the same temporary file:

```sh
samples=$(mktemp)
repos/beni-control/.venv/bin/python -B tools/beni_sim_console.py --steps 1 > "$samples" &&
repos/beni-control/.venv/bin/python -B tools/beni_sim_console.py --steps 3 >> "$samples" &&
python3 -B tools/beni_replay.py "$samples"
rm -f "$samples"
```

These snapshots are independent runs, not a continuous trajectory. The reader checks JSON syntax, duplicate fields, and the shape of the sensor, joint and command containers, not sensor units or physical plausibility. Empty input, blank lines and malformed records fail with a nonzero exit. For a bad record, stderr includes its line number; earlier valid records may already be on stdout.
