"""Run one local OpenBeni simulation and emit a JSON sensor snapshot."""

import argparse
from dataclasses import asdict
import json
import math

from beni_control.backend import SimBackend
from beni_control.controller import Controller
from beni_control.spec import Command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = Command()
    for field, default in asdict(defaults).items():
        parser.add_argument('--' + field.replace('_', '-'), type=float, default=default)
    parser.add_argument('--steps', type=int, default=25)
    args = vars(parser.parse_args())
    steps = args.pop('steps')
    if not 1 <= steps <= 10000 or any(value is not None and not math.isfinite(value) for value in args.values()):
        parser.error('use 1–10000 steps and finite control values')
    command = Command(**args)
    if command != command.clipped():
        parser.error('command outside simulator policy limits')
    sim = SimBackend()
    controller = Controller(sim)
    for _ in range(steps):
        controller.step(command)
    state = sim.read_state()
    sensors = {}
    for index in range(sim.model.nsensor):
        name = sim.model.sensor(index).name
        start = sim.model.sensor_adr[index]
        width = sim.model.sensor_dim[index]
        sensors[name] = sim.data.sensordata[start:start + width].tolist()
    print(json.dumps({'source': 'simulation', 'steps': steps, 'sim_time_s': sim.data.time,
                      'requested_command': asdict(command), 'sensors': sensors,
                      'joint_position': state.joint_pos, 'joint_velocity': state.joint_vel}, allow_nan=False))


if __name__ == '__main__':
    main()
