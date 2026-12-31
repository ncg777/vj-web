import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

const source = await readFile(new URL('../src/audio.ts', import.meta.url), 'utf8');
const { outputText } = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.ESNext } });
const { analyze, motionTimeline, Soundtrack } = await import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);
function signal(frequency = 0) {
  const sampleRate = 48000, duration = 0.5;
  const data = Float32Array.from({ length: sampleRate * duration }, (_, i) => frequency ? Math.sin(i * 2 * Math.PI * frequency / sampleRate) * 0.7 : 0);
  return { sampleRate, duration, numberOfChannels: 1, getChannelData: () => data };
}

test('audio analysis distinguishes bass and treble and leaves silence at zero', async () => {
  const bass = await analyze(signal(110));
  const treble = await analyze(signal(8000));
  const silent = await analyze(signal());
  const peak = values => {
    const frame = values.slice(10 * 64, 11 * 64);
    return frame.indexOf(Math.max(...frame));
  };
  assert.ok(peak(bass) < 20);
  assert.ok(peak(treble) > 45);
  assert.ok(Math.max(...bass) > 0.5);
  assert.ok(silent.every(value => value === 0));
  assert.deepEqual(await analyze(signal(110)), bass);
});

test('feature sampling interpolates, loops and stops at the same track boundaries as audio', () => {
  globalThis.Audio = class { loop = false; };
  const sound = new Soundtrack();
  sound.buffer = { duration: 1 };
  sound.frames = Float32Array.from({ length: 60 * 64 }, (_, i) => Math.floor(i / 64) / 60);
  sound.motion = motionTimeline(sound.frames);
  assert.ok(Math.abs(sound.sample(0.125)[0] - 0.125) < 1e-6);
  assert.deepEqual(sound.sample(1.25).slice(), sound.sample(0.25).slice());
  sound.player.loop = false;
  assert.ok(sound.sample(1).every(value => value === 0));
});

test('motion separates sustained tones from attacks and preserves silence', async () => {
  for (const [channel, hz] of [90, 900, 8000].entries()) {
    const timeline = motionTimeline(await analyze(signal(hz)));
    const sustained = timeline.slice(24 * 4, 24 * 4 + 4);
    assert.equal(sustained.indexOf(Math.max(...sustained)), channel);
    assert.ok(timeline[7] > 0.3, 'a new tone must register as an attack');
    assert.ok(sustained[3] < 0.02, 'a held tone must let the attack decay');
  }
  assert.ok(motionTimeline(await analyze(signal())).every(v => v === 0));
});

test('delayed motion follows track time across seeks, interpolation and looping', () => {
  globalThis.Audio = class {};
  const sound = new Soundtrack();
  sound.buffer = { duration: 2 };
  sound.frames = new Float32Array(120 * 64);
  sound.frames.fill(0.7, 30 * 64, 31 * 64);
  sound.motion = motionTimeline(sound.frames);
  sound.sample(0.75);
  const reference = sound.history.slice();
  assert.equal(reference[15 * 4 + 3], 255);
  assert.equal(reference[16 * 4 + 3], 0);
  sound.sample(0.75 - 0.5 / 60);
  assert.ok(Math.abs(sound.history[15 * 4 + 3] - 127.5) <= 0.5);
  sound.sample(0);
  assert.ok(sound.history.every(v => v === 0));
  sound.sample(2.75);
  assert.deepEqual(sound.history, reference);
  sound.player.loop = false;
  sound.sample(2.75);
  assert.ok(sound.history.every(v => v === 0));
});
