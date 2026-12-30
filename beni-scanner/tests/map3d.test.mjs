// node --test tests/map3d.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../src/beni_scanner/static/app.js", import.meta.url), "utf8");

test("stationary map reuses its frame until the view or cloud changes", () => {
  let draws = 0, points = 0, next;
  const gl = new Proxy({
    drawArrays(mode, start, count) {
      draws++;
      if (count === 100000) points += count;
    },
  }, { get: (obj, key) => obj[key] ?? (() => {}) });
  const rect = { width: 800, height: 600 };
  const canvas = { getBoundingClientRect: () => rect };
  const context = vm.createContext({
    window: { devicePixelRatio: 1 },
    document: { getElementById: id => id === "map3d-canvas" ? canvas : null },
    requestAnimationFrame(fn) { next = fn; return 1; },
    cancelAnimationFrame() { next = null; },
    atob,
  });
  const state = vm.runInContext(source.split("\ninitEvents();")[0] + "\nstate", context);
  state.activeTab = "map3d";
  const map = state.map3d;
  Object.assign(map, { gl, autoSpin: false });
  const cloud = {
    xyz_f32_b64: Buffer.alloc(1200000).toString("base64"),
    rgb_u8_b64: Buffer.alloc(300000).toString("base64"),
    cameras: Array.from({ length: 36 }, () => ({ pos: [0, 0, 0] })),
  };
  let time = 0;
  function run(n) {
    draws = points = 0;
    for (let i = 0; i < n; i++) {
      const frame = next;
      next = null;
      frame(time += 1000 / 60);
    }
    return [draws, points];
  }
  context.uploadMap3dCloud(cloud);
  context.startMap3dLoop();
  const idle = run(600);
  map.autoSpin = true;
  const spin = run(600);
  assert.deepEqual(idle, [4, 100000]);
  assert.deepEqual(spin, [2400, 60000000]);
  map.autoSpin = false;
  run(1);
  for (const change of [
    () => map.yaw++, () => map.pitch++, () => map.dist++, () => map.target[1]++,
    () => map.maxY++, () => map.ptSize++, () => rect.width++,
    () => {
      rect.width /= 2;
      rect.height /= 2;
      context.window.devicePixelRatio = 2;
    },
    () => context.handleVisibilityChange(),
    () => context.uploadMap3dCloud(cloud),
    () => context.uploadMap3dCloud({ ...cloud, rgb_u8_b64: Buffer.alloc(300000, 1).toString("base64") }),
    () => { context.stopMap3dLoop(); context.startMap3dLoop(); },
  ]) {
    change();
    assert.deepEqual(run(3), [4, 100000], String(change));
  }
  state.activeTab = "overview";
  assert.deepEqual(run(1), [0, 0]);
  assert.equal(next, null);
});
