# Beni Droid

Autonomous Star Wars astromech companion runtime for **Beni** (LZ110 wheeled-leg quadruped), built for real household floors and family interaction (including young children who speak to Beni like a pet without a wake word).

## Web Interfaces (`:8485`)

- **`/` (also `/mind`)** — **Mind & Companion Console**: Live FPV camera, Goal / Current Task / Doing Now / Active Brain (`S1` vs `S2`) hero cards, Direct Command Bar (instant System 1 quick actions or System 2 Neon LLM for custom tasks), predefined goals, Quiet-Hours Geofence toggle, Wake-Free DDSD toggle, Eye Brightness & Volume controls, live 2D Room World Model map (with ArUco tags, decaying clutter memory, and MPPI path preview), and unified `[S1]`/`[S2]` thought stream.
- **`/floorplan`** — **3D Metric Map & Spatial Inspector**: 3D point cloud orbit, Clean Blueprint view, PnP inliers, EKF uncertainty, semantic walls/doors/furniture, and tap-to-navigate.
- **`/trackpad`** — **50 Hz FPV Pilot**: Browser Pointer-Lock/Glide manual control + native macOS 120 Hz trackpad pilot (`scripts/mac_trackpad_pilot.py`).

## Dual-Process Intelligence

- **System 1 (Fast Local Reflex, `< 100 ms`)**:
  - **Voice & Wake-Word-Free DDSD**: Local Parakeet STT (`beni_droid.local_stt_server`, `:8486`) + Wespeaker voiceprints for every enrolled household member (see [Household roster](#household-roster)) + OpenCV YuNet 5-point head-pose/eye-gaze + acoustic SNR/prosody + pet-command lexical intent vs. human-vocative/TV rejection.
  - **2.5D Obstacle-Proof Navigation**: Live metric depth (VLoc server `:8488/v1/depth/traversability`) + 3-minute decaying Frame-A `LocalObstacleMemory` + 31-arc vectorized MPPI local planner + 4-tier adaptive rug/lip stance controller (`height`, `SPORT` gear, fail-closed `AUTO_JUMP`).
  - **Localization & Safety**: `< 3 ms` ArUco 6-DoF + PnP VLoc (on your Mac) fused in a planar EKF, hard quiet-hours geofence, pickup/tilt interlock, battery floors, and single cancelable motion ownership (`STOP` preempts all tasks).
- **System 2 (Async Spatial & Custom Reasoning, `gemini-4-neon-xhigh · low`)**:
  - Continuously refines semantic room understanding in the background on meaningfully novel viewpoints (`>= 28°` yaw or `>= 0.45 m` shift).
  - Automatically assists when System 1 gets stuck (`request_unstick_advice`) and plans custom multi-step user instructions (`plan_direct_instruction`) while respecting hard System-1 geofence and safety boundaries.

## Household roster

Beni knows who lives with it from a JSON roster, never from the code: ids, display names, role (`owner` |
`family_adult` | `family_child`), age group, height, preferred speed, name aliases and optional profile text, plus an
optional `child_voice_tiebreak` for two children whose voiceprints score close together, and optional
`extra_wake_words`: words your speech-to-text tends to hear instead of "Beni", which then wake it too. The roster is found at
`BENI_HOUSEHOLD_FILE`, else `<data dir>/household.json` (data dir: `BENI_DATA_DIR`, default `beni-droid/data`).

The bundled `src/beni_droid/household.example.json` is a fictional family used by the simulator, `scripts/dev`,
`scripts/smoke` and the tests. The live (physical robot) service refuses to start without a roster of your own: copy
the example, describe your household, and point `BENI_HOUSEHOLD_FILE` at it. `household.json` is git-ignored; keep it
out of version control.

## Configuration

Settings come from `BENI_*` variables in the process environment. Only API keys are also read from `./.env`,
`~/.env` and `~/.hermes/.env`. Everything else, including `BENI_HOUSEHOLD_FILE`, the URLs below and
`BENI_SYSTEM2_API_BASE`, must be exported, for example by sourcing an env file with `set -a` in your launcher. The
local model servers default to this host: `BENI_LOCAL_STT_URLS` (`http://127.0.0.1:8486`), `BENI_LOCAL_VLM_URLS`
(`http://127.0.0.1:8487`) and `BENI_LOCAL_VLOC_URLS` (`http://127.0.0.1:8488`), each a comma-separated list tried in
order. System-2 is off unless `BENI_SYSTEM2_API_BASE` (an OpenAI-compatible endpoint) and `BENI_SYSTEM2_API_KEY`
are both set.

## Development

Run the live service on your Mac (e.g. as a launchd agent, port 8485) from its own checkout. Develop in a separate
clone and use port 8495 via `scripts/dev`. Agent and contributor rules are in [`AGENTS.md`](AGENTS.md).

```bash
scripts/bootstrap   # create .venv (fresh clone / worktree)
scripts/verify      # lint + motor-axis ratchet + offline tests
scripts/dev         # service against the simulator, offline, http://127.0.0.1:8495/
scripts/smoke       # simulator navigation smoke test
```

### Replay measurement reports offline

The December gear probe logged the same joystick word for different requests.
[The incident record](tests/test_gear_probe_honest.py) explains why a success flag alone
could not establish what reached the robot. The reporting eval uses synthetic gear and
sysid replies, including clean runs, explicit stops, and conflicting evidence.

After `scripts/bootstrap`, run `scripts/verify tests/test_plant_reports.py` to check each
CLI's final verdict and exit code against an in-memory service. No robot or model is involved.

To grade saved agent answers separately, give the agent only the JSON from the first
command. It includes the task and the relevant rules from [AGENTS.md](AGENTS.md).
The second command reads a JSON object with one verdict per report ID.

```bash
scripts/lib/offline-run .venv/bin/python tests/test_plant_reports.py > reports.json
scripts/lib/offline-run .venv/bin/python tests/test_plant_reports.py --grade < answers.json
```

Each exact verdict earns one point. Missing or extra IDs invalidate the submission.
The grader exits zero only for a perfect result. CLI results measure the tools an agent
can use. They cannot establish how often an agent makes these mistakes.
