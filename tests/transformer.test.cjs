const test = require('node:test');
const assert = require('node:assert/strict');
const Transformer = require('../transformer.js');

test('byte tokenizer round-trips Russian and emoji text', () => {
  const source = 'Привет, мир! 🎹';
  assert.equal(Transformer.decodeText(Transformer.encodeText(source)), source);
});

test('default architecture parameter estimate is stable', () => {
  assert.equal(
    Transformer.estimateParameters({ context: 32, embedding: 32, heads: 4, feedForward: 64 }),
    256 * 32 + 32 * 32 + 4 * 32 * 32 + 2 * 32 * 64 + 64 + 5 * 32
  );
});

test('rejects attention dimensions that cannot be split into heads', () => {
  assert.throws(() => Transformer.estimateParameters({ embedding: 30, heads: 4 }), /делиться/);
  assert.throws(() => new Transformer({ embedding: 30, heads: 4 }), /делиться/);
});

test('clamps context and embedding to safe bounds', () => {
  const model = new Transformer({ context: 999, embedding: 999, heads: 8, feedForward: 9999 });
  assert.equal(model.C, 128);
  assert.equal(model.D, 128);
  assert.equal(model.FF, 512);
});

test('tiny Transformer performs a finite training step and round-trips weights', async () => {
  try {
    global.tf = require('@tensorflow/tfjs');
  } catch {
    return; // Local lightweight test runs may omit the optional runtime dependency.
  }
  const model = await Transformer.create({ context: 4, embedding: 8, heads: 2, feedForward: 16 });
  const loss = model.trainStep('hello world hello world hello world');
  assert.ok(Number.isFinite(loss));
  const saved = model.serialize();
  const restored = await Transformer.fromJSON(saved);
  assert.equal(restored.parameterCount(), model.parameterCount());
  assert.ok(restored.generate('hi', 3).startsWith('hi'));
  model.dispose();
  restored.dispose();
});
