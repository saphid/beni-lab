# Beni Lab

Beni and Microduck development workspace on **lxso3**, registered in T3 Code as **Beni Lab**.

Project ID: `e34e8dcb-bb9e-47c2-ae05-1b93c686b9aa`.
The project uses local workspace mode and includes saved simulator status, logs and test actions.
[t3-project.json](t3-project.json) records the verified registration; [verification.json](verification.json)
records successful execution of all three saved actions.

## Start here

The Beni simulator is installed and running as the user service `beni-control-sim.service`.
It listens on UDP **127.0.0.1:9870** on lxso3. Teleop must run there (SSH is fine).

```sh
# From your laptop: interactive simulator control
ssh -t lxso3 'cd /home/saphid/projects/beni-control && TERM=xterm-256color .venv/bin/beni-teleop'
```

Use `w` to move forward, Space to stop, and Esc to exit. On lxso3:

```sh
systemctl --user --no-pager status beni-control-sim.service
journalctl --user -u beni-control-sim.service -n 50 --no-pager
cd /home/saphid/projects/beni-control && .venv/bin/pytest -q
```

T3 has saved actions for simulator status, recent logs and controller tests.
Physical Beni has not been connected or moved by this setup. The upstream real-robot
controller remains hardware-unverified; a passing simulation does not diagnose a leg fault.

## Selected projects

| Directory | Upstream | Why it is here | Setup status |
| --- | --- | --- | --- |
| [repos/beni-control](repos/beni-control) | [Riti0208/beni-control](https://github.com/Riti0208/beni-control) | Python controller, MuJoCo simulator, keyboard teleop, mock robot | Installed; simulator running; 37 upstream tests passed |
| [repos/open-beni](repos/open-beni) | [Mondo-Robotics/open-beni](https://github.com/Mondo-Robotics/open-beni) | Official Beni models, policies, PPO training, browser simulation and export | Source and assets cloned; training environment not installed |
| [repos/microduck](repos/microduck) | [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck) | Official robot runtime, robotctl/duckctl, control protocols, policies and simulation documentation | Source cloned; daemons not built or started |
| [repos/microduck_rl](repos/microduck_rl) | [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) | Official MuJoCo/PPO tasks, actuator models, fall recovery, ONNX export | Source cloned; training environment not installed |
| [repos/microduck-mcp](repos/microduck-mcp) | [aj-dev-smith/microduck-mcp](https://github.com/aj-dev-smith/microduck-mcp) | Simulation agent tools, camera sensing, behavior machines | Source cloned; compatibility work needed before running |
| [repos/awesome-microduck](repos/awesome-microduck) | [joeynyc/awesome-microduck](https://github.com/joeynyc/awesome-microduck) | Curated community projects and further research | Ready to browse |

The two useful entry points for further work are the working Beni controller and
[Microduck's official simulation guide](repos/microduck/docs/robot/simulation.md).
The official simulation runs the real daemons against a MuJoCo body; read its prerequisites
before building or launching it. No Microduck simulation is running in this workspace.

### Community MCP compatibility

At the pinned revisions, microduck-mcp's documented launch command expects
`../microduck/policies`, but that directory is absent from the current official runtime
checkout. Its Python environment and policy assets have not been installed, and its
runtime compatibility has not been verified. Treat it as an adaptation reference rather
than a ready-to-launch MCP server. No MCP registration or credentials were added.

## What transfers between the robots

Both projects use MuJoCo, reinforcement learning and exported neural policies. The useful
overlap is simulation, reward design, actuator modelling, intent-based control and ONNX
inference. Their bodies, joint layouts, observations and hardware protocols differ;
Microduck policies and motor commands cannot be loaded directly onto Beni.

OpenBeni's training source is available, but a supported retail custom-policy installation
path has not been established. Microduck RL's documented local training needs CUDA.
No GPU training readiness was verified on lxso3 and no training jobs were started.

## Workspace maintenance

The five additional repositories are shallow Git submodules pinned by the parent commit.
[manifest.json](manifest.json) records the initial revisions and setup status.
`repos/beni-control` is a relative symlink to the existing `../beni-control` installation
beside this workspace; its service and Python environment stay at their existing paths.
This link is specific to this host layout and is not included by submodule initialization.

```sh
cd /home/saphid/projects/beni-lab
git submodule status
git submodule update --init --recursive  # restore the recorded revisions
```

Use T3's **local** workspace mode for this lab. The linked live controller is shared:
worktree isolation of the parent does not isolate it. Inspect each upstream repository's
instructions before editing it. Review upstream changes deliberately rather than updating
all submodules automatically. Build Python environments inside the relevant repository;
do not install the GPU training stacks into the working controller's venv.

No GitHub repository, issue, PR or new T3 thread was created for this local workspace.

Registration used the running host version's supported `t3 project add` CLI. Project actions,
icon and local workspace mode were applied through the supported project HTTP API using a
temporary scoped session, revoked after use. The linked MCP route has a separate permission
restriction; it does not imply that the calling thread lacks Full access.
