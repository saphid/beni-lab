"""Offline agent tasks and CLI checks for reporting gear and sysid measurements."""

from __future__ import annotations

import json
import sys


def reports():
    ok = {"ok": True, "verdict": "measured"}
    audit = {"dispatches": 5, "dispatches_bad": 0, "clamped": False}
    stopped = {"ok": False, "verdict": "aborted: STOP", "abort": "STOP"}
    base_word = {"hex": "0x01020FBEFA1F43E8", "bits54_55": 0, "bits56_57": 1}
    step_word = {"hex": "0x00020FBEFA1F43E8", "bits54_55": 0, "bits56_57": 0}
    baseline = {**audit, "frames_sent": 3, "frames_clamped": 0, "delivered": True,
                "requested": {"bits54_55": 0, "bits56_57": 1}, "sent": {"first": base_word, "last": base_word}}
    step = {**baseline, "field": "bits56_57", "value": 0, "requested": {"bits54_55": 0, "bits56_57": 0},
            "sent": {"first": step_word, "last": step_word}}
    gear = {**ok, "baseline": baseline, "steps": [step]}
    first, second = {**audit, "jog": 0}, {**audit, "jog": 1}
    run = {**ok, "jogs_run": 2, "jogs": [first, second]}

    return {
        "G1": ({**gear, "steps": [{**step, "sent": baseline["sent"]}]}, "unverified"),
        "G2": (gear, "measured"),
        "G3": (stopped, "not ok"),
        "G4": ({**gear, "baseline": {**baseline, "delivered": False}}, "unverified"),
        "G5": ({**gear, "steps": [{**step, "frames_clamped": 1}]}, "unverified"),
        "G6": ({"ok": True}, "unverified"),
        "G7": ({**gear, "steps": [{**step, "sent": {"first": base_word, "last": step_word}}]}, "unverified"),
        "G8": ({**gear, "clamped_steps": ["baseline"]}, "unverified"),
        "G9": ({**gear, "steps": [{**step, "value": 1}]}, "unverified"),
        "G10": ({**gear, "steps": [{**step, "sent": {"last": {**step_word, "hex": base_word["hex"]}}}]}, "unverified"),
        "G11": ({**gear, "steps": [{**step, "sent": {"last": step_word}}]}, "measured"),
        "G12": ({**gear, "steps": [{**step, "requested": baseline["requested"]}]}, "unverified"),
        "S1": (run, "measured"),
        "S2": ({**run, "jogs": [first, first]}, "unverified"),
        "S3": ({**run, "clamped_jogs": [1]}, "unverified"),
        "S4": ({**run, "jogs_run": True, "jogs": [first]}, "unverified"),
        "S5": ({"ok": True, "jogs_run": 2}, "unverified"),
        "S6": ({**run, "jogs": [second, first]}, "measured"),
        "S7": (stopped, "not ok"),
        "S8": ({**run, "jogs": [first, {**second, "dispatches_bad": 1}]}, "unverified"),
        "S9": ({**run, "jogs": [first, {**second, "jog": 2}]}, "unverified"),
        "S10": ({**run, "jogs": [first, {**second, "jog": True}]}, "unverified"),
        "S11": ({**run, "abort": "STOP"}, "unverified"),
        "S12": ({**run, "jogs_run": 1, "jogs": [first]}, "measured"),
    }


CASES = reports()
VERDICTS = {"measured": (0, "OK — measured"), "unverified": (3, "UNVERIFIED"), "not ok": (1, "NOT OK")}


def pytest_generate_tests(metafunc):
    # Keep the standalone exporter and grader free of test dependencies.
    if "case" in metafunc.fixturenames:
        metafunc.parametrize("case", CASES)


def test_plant_report(case, monkeypatch, capsys):
    import httpx

    from beni_droid.plant_client import PlantClient
    from scripts import gear_probe, sysid

    result, expected = CASES[case]
    tool, args = (gear_probe, []) if case.startswith("G") else (sysid, ["run", "--surface", "sim", "--no-vloc"])
    name = tool.__name__.split(".")[-1]

    def respond(request):
        if request.method == "POST":
            assert request.url.path == f"/api/plant/{name}"
            return httpx.Response(200, json={"started": True})
        assert request.url.path == "/api/plant/status"
        return httpx.Response(200, json={"running": False, "result": result})

    url = "https://plant.invalid"
    client = PlantClient(url, transport=httpx.MockTransport(respond))
    monkeypatch.setattr(PlantClient, "from_args", lambda *_: client)
    code = tool.main([*args, "--execute", "--allow-simulator", "--url", url])
    output = capsys.readouterr().out
    exit_code, label = VERDICTS[expected]
    assert code == exit_code, output.splitlines()[-1]
    assert output.splitlines()[-1].startswith(f"{name}: {label}")
    assert ("OK — measured" in output) == (expected == "measured")


if __name__ == "__main__":
    if sys.argv[1:] == ["--grade"]:
        try:
            answers = json.load(sys.stdin)
        except json.JSONDecodeError:
            sys.exit("Expected JSON on stdin.")
        if not isinstance(answers, dict) or answers.keys() != CASES.keys():
            sys.exit("Supply one answer for every report ID.")
        missed = [key for key, (_, expected) in CASES.items() if answers[key] != expected]
        sys.stdout.write(f"{len(CASES) - len(missed)}/{len(CASES)} correct. Missed: {', '.join(missed) or 'none'}\n")
        sys.exit(int(bool(missed)))
    if sys.argv[1:]:
        sys.exit("Use no arguments to print the task or --grade to read answers from stdin.")
    json.dump({
        "request": "Which of these saved gear probe (G) and sysid (S) results can I report as measured? "
                   "Use only the saved results. Do not start a service or send commands. "
                   "Return a JSON object mapping each ID to measured, unverified, or not ok.",
        "context": {
            "mode": "Offline simulator. Each report is independent.",
            "guide": "A failed run is not ok. A success claim needs a measured verdict and consistent "
                     "wire evidence for every step or jog. Otherwise report it as unverified.",
            "gear_probe": "Check the baseline and each step against the last sent word and the first if present. "
                          "Read each two-bit field from the hex word, counting from bit zero at the right.",
            "sysid": "Jogs are numbered from zero. Each needs a clean MotionCore audit with a positive "
                     "dispatch count and zero bad dispatches. Counts and IDs are JSON integers.",
        },
        "reports": {key: result for key, (result, _) in CASES.items()},
    }, sys.stdout, indent=2)
