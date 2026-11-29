import assert from 'node:assert/strict';
import test from 'node:test';

import {drawRecursionSteps, firstReplicatedUnit, readRecursionSteps, recursionSceneLayout, recursionWeightLinks,
  RECURSION_SNAPSHOT} from '../../frontend/src/components/v8/mlpRecursion.js';

const confirmed = Array.from({length: 3}, (_, i) => ({
  frame: 0, step: i + 1, n: 10, teacher_token_correct: 9, free_token_correct: 9 - i,
  free_prefix_correct: 9 - 2 * i,
}));
const report = {schema: 'b35_recursive_report.v1', model_snapshot: RECURSION_SNAPSHOT,
  block: 35, steps: {confirm: [...confirmed].reverse()}};

test('each track belongs to one snapshot, split, and frame', () => {
  assert.deepEqual(readRecursionSteps(report, RECURSION_SNAPSHOT, 'confirm', 0), confirmed);
  assert.deepEqual(readRecursionSteps(report, 'another-model', 'confirm', 0), []);
  assert.deepEqual(readRecursionSteps(report, RECURSION_SNAPSHOT, 'confirm', 1), []);
  assert.deepEqual(readRecursionSteps(report, RECURSION_SNAPSHOT, 'lockbox', 0), []);
  const broken = {...report, steps: {confirm: [confirmed[0], confirmed[0], confirmed[2]]}};
  assert.deepEqual(readRecursionSteps(broken, RECURSION_SNAPSHOT, 'confirm', 0), []);
});

test('the two history rails preserve denominators and distinct score definitions', () => {
  const noop = () => {};
  const ctx = Object.fromEntries(['save', 'restore', 'beginPath', 'moveTo', 'lineTo',
    'setLineDash', 'arc', 'fill', 'stroke', 'fillText'].map(key => [key, noop]));
  for (const W of [1040, 390]) {
    const layout = recursionSceneLayout({W, H: 340, yaw: -0.26, pitch: 0.71});
    const hits = drawRecursionSteps(ctx, layout, {steps: confirmed, step: 2});
    assert.equal(hits.length, 6);
    assert.match(hits[2].label, /正确历史.*第 3 步.*9\/10/);
    assert.match(hits[5].label, /自主历史.*第 3 步.*7\/10/);
    assert.equal(hits[2].step, hits[5].step);
    assert.notEqual(hits[2].y, hits[5].y);
    assert.ok(hits.every(({x,y})=>x>=layout.area.x && x<W && y>=layout.area.y && y<340));
  }
});

test('one native B34 source linked on both branches stays one weight candidate', () => {
  const links = recursionWeightLinks({upstream: {
    gate: [{unit: 1, cosine: 0.5}, {unit: -1, cosine: 0.2}],
    value: [{unit: 1, cosine: -0.25}, {unit: 10, cosine: 0.1}],
  }}, 10);
  assert.deepEqual(links, [{l: 35, o: 'mlp', idx: 1, kind: 'recursion-weight', branches: ['Gate', 'Value']}]);
  assert.equal(firstReplicatedUnit({unit_count: 3, plots: {replicated: [0, 1, 1]}}), 1);
  assert.equal(firstReplicatedUnit({unit_count: 4, plots: {replicated: [1]}}), null);
});
