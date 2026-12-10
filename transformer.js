/* Mini AI Transformer v1 — browser-side decoder-only byte language model.
 * TensorFlow.js is loaded lazily; all training runs on the user's device.
 * Cloudflare Worker is intentionally not used for gradient computation.
 */
(function (root) {
  'use strict';
  const TFJS_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
  let tfPromise = null;

  async function loadTensorFlow() {
    if (root.tf) return root.tf;
    if (!tfPromise) {
      tfPromise = new Promise((resolve, reject) => {
        const existing = document.querySelector('script[data-mini-ai-tfjs]');
        const script = existing || document.createElement('script');
        const fail = () => { script.remove(); reject(new Error('Не удалось загрузить TensorFlow.js. Проверь интернет-соединение и повтори попытку.')); };
        script.src = TFJS_URL;
        script.async = true;
        script.dataset.miniAiTfjs = '1';
        script.onload = () => root.tf ? resolve(root.tf) : fail();
        script.onerror = fail;
        if (!existing) document.head.appendChild(script);
      }).then(async tf => {
        try { const webglReady = await tf.setBackend('webgl'); if (!webglReady) await tf.setBackend('cpu'); } catch (_) { await tf.setBackend('cpu'); }
        await tf.ready();
        return tf;
      }).catch(error => { tfPromise = null; throw error; });
    }
    return tfPromise;
  }

  function bytesOf(text) { return Array.from(new TextEncoder().encode(String(text || ''))); }
  function decodeBytes(bytes) { return new TextDecoder('utf-8').decode(new Uint8Array(bytes)); }

  class MiniTransformer {
    constructor(config = {}) {
      this.version = 1;
      this.C = Math.max(4, Math.min(128, Math.floor(config.context || 32)));
      this.D = Math.max(8, Math.min(128, Math.floor(config.embedding || 32)));
      this.heads = Math.max(1, Math.min(8, Math.floor(config.heads || 4)));
      if (this.D % this.heads) throw new Error('Размер embedding должен делиться на число attention heads');
      this.FF = Math.max(this.D, Math.min(512, Math.floor(config.feedForward || this.D * 2)));
      this.V = 256;
      this.tf = null;
      this.vars = [];
      this.optimizer = null;
      this.weights = {};
      this.disposed = false;
    }

    async initialize() {
      if (this.vars.length) return this;
      const tf = this.tf = await loadTensorFlow();
      const init = (name, shape, scale) => {
        const initial = scale === 'ones' ? tf.ones(shape) : scale === 'zeros' ? tf.zeros(shape) : tf.randomNormal(shape, 0, scale || 0.02);
        const value = tf.variable(initial, true, 'mai_' + name + '_' + Math.random().toString(36).slice(2));
        initial.dispose();
        this.weights[name] = value;
        this.vars.push(value);
        return value;
      };
      const d = this.D;
      init('tokenEmb', [256, d], 0.04);
      init('positionEmb', [this.C, d], 0.02);
      init('wq', [d, d], 1 / Math.sqrt(d)); init('wk', [d, d], 1 / Math.sqrt(d));
      init('wv', [d, d], 1 / Math.sqrt(d)); init('wo', [d, d], 1 / Math.sqrt(d));
      init('ln1g', [d], 'ones'); init('ln1b', [d], 'zeros');
      init('w1', [d, this.FF], 1 / Math.sqrt(d)); init('b1', [this.FF], 'zeros');
      init('w2', [this.FF, d], 1 / Math.sqrt(this.FF)); init('b2', [d], 'zeros');
      init('ln2g', [d], 'ones'); init('ln2b', [d], 'zeros');
      this.optimizer = tf.train.adam(0.001);
      return this;
    }

    _layerNorm(x, gamma, beta) {
      const moments = this.tf.moments(x, -1, true);
      return x.sub(moments.mean).mul(moments.variance.add(1e-5).rsqrt()).mul(gamma).add(beta);
    }

    _forward(ids) {
      const tf = this.tf, w = this.weights, t = ids.shape[1], d = this.D, depth = d / this.heads;
      const token = tf.gather(w.tokenEmb, ids).reshape([1, t, d]);
      const pos = tf.slice(w.positionEmb, [0, 0], [t, d]).expandDims(0);
      const x0 = token.add(pos);
      // Run dense projections as rank-2 matmuls. TensorFlow.js can produce
      // incorrectly batched gradients when a [1, T, D] tensor is multiplied
      // directly by a rank-2 trainable weight [D, D].
      const xFlat = x0.reshape([t, d]);
      const splitHeads = x => x.reshape([1, t, this.heads, depth]).transpose([0, 2, 1, 3]);
      const q = splitHeads(xFlat.matMul(w.wq));
      const k = splitHeads(xFlat.matMul(w.wk));
      const v = splitHeads(xFlat.matMul(w.wv));
      let scores = tf.matMul(q, k, false, true).div(Math.sqrt(depth));
      const mask = [];
      for (let row = 0; row < t; row++) for (let col = 0; col < t; col++) mask.push(col <= row ? 1 : 0);
      const causal = tf.tensor4d(mask, [1, 1, t, t], 'float32').cast('bool').tile([1, this.heads, 1, 1]);
      scores = tf.where(causal, scores, tf.fill(scores.shape, -1e9));
      const attention = tf.softmax(scores, -1);
      const attended = tf.matMul(attention, v).transpose([0, 2, 1, 3]).reshape([t, d]);
      const projected = attended.matMul(w.wo).reshape([1, t, d]);
      const residual1 = x0.add(projected);
      const norm1 = this._layerNorm(residual1, w.ln1g, w.ln1b);
      const normFlat = norm1.reshape([t, d]);
      const ff = tf.relu(normFlat.matMul(w.w1).add(w.b1)).matMul(w.w2).add(w.b2).reshape([1, t, d]);
      const hidden = this._layerNorm(norm1.add(ff), w.ln2g, w.ln2b);
      const last = tf.slice(hidden, [0, t - 1, 0], [1, 1, d]).reshape([d]);
      return last.reshape([1, d]).matMul(w.tokenEmb, false, true).reshape([256]);
    }

    trainStep(text) {
      if (!this.tf || !this.vars.length) throw new Error('Сначала инициализируй Transformer');
      const bytes = text instanceof Uint8Array || Array.isArray(text) ? text : bytesOf(text);
      if (bytes.length <= this.C) throw new Error('Корпус должен быть длиннее контекста в байтах');
      const start = Math.floor(Math.random() * (bytes.length - this.C));
      const input = bytes.slice(start, start + this.C);
      const target = bytes[start + this.C];
      const tf = this.tf;
      const loss = tf.tidy(() => this.optimizer.minimize(() => {
        const ids = tf.tensor2d(input, [1, this.C], 'int32');
        const logits = this._forward(ids);
        const label = tf.oneHot(tf.tensor1d([target], 'int32'), 256);
        return tf.losses.softmaxCrossEntropy(label, logits.expandDims(0)).mean();
      }, true, this.vars));
      if (!loss) throw new Error('Оптимизатор не вернул loss');
      const value = loss.dataSync()[0];
      loss.dispose();
      if (!Number.isFinite(value)) throw new Error('Loss стал NaN или Infinity');
      return value;
    }

    async train(text, steps, onProgress = () => {}, shouldStop = () => false) {
      await this.initialize();
      const total = Math.max(1, Math.min(1000000, Math.floor(steps || 1)));
      const encodedCorpus = new Uint8Array(bytesOf(text));
      if (encodedCorpus.length <= this.C) throw new Error('Корпус должен быть длиннее контекста в байтах');
      let loss = NaN, completed = 0;
      for (let i = 0; i < total; i++) {
        if (shouldStop()) break;
        loss = this.trainStep(encodedCorpus);
        completed++;
        if (completed % 10 === 0 || completed === total) {
          await onProgress({ step: completed, total, progress: completed / total, loss });
          await new Promise(resolve => setTimeout(resolve, 0));
        }
      }
      return { steps: completed, loss, stopped: shouldStop() };
    }

    generate(seed = '', length = 160, temperature = 0.85) {
      if (!this.tf || !this.vars.length) throw new Error('Transformer ещё не инициализирован');
      const tf = this.tf, output = bytesOf(seed);
      const count = Math.max(1, Math.min(2048, Math.floor(length || 160)));
      const temp = Math.max(0.1, Math.min(2, Number(temperature) || 0.85));
      for (let n = 0; n < count; n++) {
        const context = output.slice(-this.C);
        while (context.length < this.C) context.unshift(32);
        const logits = tf.tidy(() => this._forward(tf.tensor2d(context, [1, this.C], 'int32')).dataSync());
        let max = -Infinity;
        for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
        const probs = new Float64Array(256); let sum = 0;
        for (let i = 0; i < 256; i++) { probs[i] = Math.exp((logits[i] - max) / temp); sum += probs[i]; }
        let pick = Math.random() * sum, token = 0;
        for (; token < 255; token++) { pick -= probs[token]; if (pick <= 0) break; }
        output.push(token);
      }
      return decodeBytes(output);
    }

    parameterCount() { return this.vars.reduce((n, v) => n + v.size, 0); }

    serialize() {
      if (!this.tf || !this.vars.length) throw new Error('Нельзя экспортировать неинициализированную модель');
      const weights = {};
      for (const [name, variable] of Object.entries(this.weights)) weights[name] = Array.from(variable.dataSync());
      return { type: 'mini-ai-transformer', version: this.version, config: { context: this.C, embedding: this.D, heads: this.heads, feedForward: this.FF }, weights };
    }

    async restore(data) {
      if (!data || data.type !== 'mini-ai-transformer' || data.version !== 1 || !data.weights) throw new Error('Неподдерживаемый формат Transformer');
      await this.initialize();
      for (const [name, variable] of Object.entries(this.weights)) {
        const values = data.weights[name];
        if (!Array.isArray(values) || values.length !== variable.size || values.some(x => !Number.isFinite(x))) throw new Error('Повреждены веса: ' + name);
        const tensor = this.tf.tensor(values, variable.shape);
        variable.assign(tensor); tensor.dispose();
      }
      return this;
    }

    dispose() {
      if (this.disposed) return;
      for (const variable of this.vars) variable.dispose();
      if (this.optimizer) this.optimizer.dispose();
      this.vars = []; this.weights = {}; this.disposed = true;
    }

    static encodeText(text) { return bytesOf(text); }
    static decodeText(bytes) { return decodeBytes(bytes); }
    static estimateParameters(config = {}) {
      const C = Math.max(4, Math.min(128, Math.floor(config.context || 32)));
      const D = Math.max(8, Math.min(128, Math.floor(config.embedding || 32)));
      const heads = Math.max(1, Math.min(8, Math.floor(config.heads || 4)));
      if (D % heads) throw new Error('Размер embedding должен делиться на число attention heads');
      const FF = Math.max(D, Math.min(512, Math.floor(config.feedForward || D * 2)));
      return 256 * D + C * D + 4 * D * D + 2 * D * FF + FF + 5 * D;
    }
    static async create(config) { const model = new MiniTransformer(config); await model.initialize(); return model; }
    static async fromJSON(data) { const model = new MiniTransformer(data.config); await model.restore(data); return model; }
  }

  root.MiniAITransformer = MiniTransformer;
  root.MiniAILoadTensorFlow = loadTensorFlow;
  if (typeof module !== 'undefined' && module.exports) module.exports = MiniTransformer;
})(typeof window !== 'undefined' ? window : globalThis);
