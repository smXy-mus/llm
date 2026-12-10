// Mini AI — серверная часть Cloudflare Worker (ES2022).

const MAX_BODY = 20 * 1024 * 1024;
const MAX_OPS = 100_000_000;

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, X-User-Id",
  "Access-Control-Max-Age": "86400",
};

class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      ...CORS,
      "Content-Type": "application/json; charset=utf-8",
    },
  });
}

// Читаем JSON с ограничением размера, включая запросы без Content-Length.
async function readJson(request) {
  const declared = Number(request.headers.get("Content-Length") || 0);
  if (declared > MAX_BODY) {
    throw new HttpError(413, "Тело запроса больше 20 МБ");
  }
  if (!request.body) throw new HttpError(400, "Ожидалось JSON-тело");

  const reader = request.body.getReader();
  const chunks = [];
  let size = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > MAX_BODY) {
      await reader.cancel();
      throw new HttpError(413, "Тело запроса больше 20 МБ");
    }
    chunks.push(value);
  }

  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }

  try {
    return JSON.parse(new TextDecoder().decode(bytes));
  } catch {
    throw new HttpError(400, "Некорректный JSON");
  }
}

// Проверяем идентификатор пользователя из заголовка.
function userIdFrom(request) {
  const id = request.headers.get("X-User-Id") || "";
  if (id.length < 8 || id.length > 64 || !/^[a-z0-9-]+$/.test(id)) {
    throw new HttpError(400, "Некорректный или отсутствующий X-User-Id");
  }
  return id;
}

function numberArray(value, expected, name) {
  if (!Array.isArray(value) || value.length !== expected) {
    throw new HttpError(400, `Неверный размер массива ${name}`);
  }
  for (const n of value) {
    if (typeof n !== "number" || !Number.isFinite(n)) {
      throw new HttpError(400, `Массив ${name} содержит нечисловые значения`);
    }
  }
  return value;
}

// Проверяем архитектуру и размеры модели до вычислений.
function validateModel(model) {
  if (!model || typeof model !== "object" || Array.isArray(model)) {
    throw new HttpError(400, "Поле model должно быть объектом");
  }

  const { vocab, C, E, H } = model;
  if (
    !Array.isArray(vocab) || vocab.length < 1 || vocab.length > 256 ||
    vocab.some(ch => typeof ch !== "string" || Array.from(ch).length !== 1) ||
    new Set(vocab).size !== vocab.length
  ) {
    throw new HttpError(400, "vocab должен содержать от 1 до 256 уникальных символов");
  }

  if (
    !Number.isInteger(C) || C < 1 || C > 64 ||
    !Number.isInteger(H) || H < 1 || H > 512 ||
    !Number.isInteger(E) || E < 1 || E > 256
  ) {
    throw new HttpError(400, "Недопустимые размеры C, E или H");
  }

  const V = vocab.length;
  const inputSize = C * E;

  return {
    vocab, V, C, E, H, inputSize,
    Emb: numberArray(model.Emb, V * E, "Emb"),
    W1: numberArray(model.W1, H * inputSize, "W1"),
    b1: numberArray(model.b1, H, "b1"),
    W2: numberArray(model.W2, V * H, "W2"),
    b2: numberArray(model.b2, V, "b2"),
  };
}

// Один шаг обучения на Worker. Ограничиваем CPU-нагрузку каждого запроса.
function trainServerStep(m, chars, tokenIndex, learningRate = 0.025) {
  const start = Math.floor(Math.random() * (chars.length - m.C));
  const context = new Array(m.C);
  for (let i = 0; i < m.C; i++) context[i] = tokenIndex.get(chars[start + i]) ?? 0;
  const target = tokenIndex.get(chars[start + m.C]) ?? 0;

  const x = new Float32Array(m.inputSize);
  for (let c = 0; c < m.C; c++) {
    const from = context[c] * m.E;
    for (let e = 0; e < m.E; e++) x[c * m.E + e] = m.Emb[from + e];
  }

  const hidden = new Float32Array(m.H);
  for (let h = 0; h < m.H; h++) {
    let sum = m.b1[h], offset = h * m.inputSize;
    for (let i = 0; i < m.inputSize; i++) sum += m.W1[offset + i] * x[i];
    hidden[h] = Math.max(0, sum);
  }

  const logits = new Float64Array(m.V);
  let maxLogit = -Infinity;
  for (let v = 0; v < m.V; v++) {
    let sum = m.b2[v], offset = v * m.H;
    for (let h = 0; h < m.H; h++) sum += m.W2[offset + h] * hidden[h];
    logits[v] = sum;
    if (sum > maxLogit) maxLogit = sum;
  }
  let total = 0;
  for (let v = 0; v < m.V; v++) {
    logits[v] = Math.exp(logits[v] - maxLogit);
    total += logits[v];
  }
  if (!Number.isFinite(total) || total <= 0) throw new HttpError(422, "Ошибка softmax при серверном обучении");
  for (let v = 0; v < m.V; v++) logits[v] /= total;

  const loss = -Math.log(Math.max(1e-8, logits[target]));
  logits[target] -= 1;
  const dHidden = new Float32Array(m.H);
  for (let v = 0; v < m.V; v++) {
    const offset = v * m.H;
    for (let h = 0; h < m.H; h++) {
      dHidden[h] += m.W2[offset + h] * logits[v];
      m.W2[offset + h] -= learningRate * logits[v] * hidden[h];
    }
    m.b2[v] -= learningRate * logits[v];
  }

  const dX = new Float32Array(m.inputSize);
  for (let h = 0; h < m.H; h++) {
    const grad = hidden[h] > 0 ? dHidden[h] : 0;
    const offset = h * m.inputSize;
    for (let i = 0; i < m.inputSize; i++) {
      dX[i] += m.W1[offset + i] * grad;
      m.W1[offset + i] -= learningRate * grad * x[i];
    }
    m.b1[h] -= learningRate * grad;
  }
  for (let c = 0; c < m.C; c++) {
    const offset = context[c] * m.E;
    for (let e = 0; e < m.E; e++) m.Emb[offset + e] -= learningRate * dX[c * m.E + e];
  }
  return loss;
}

// Поиск по открытой энциклопедии Wikipedia. Клиент сохраняет найденное в IndexedDB.
async function searchKnowledge(request) {
  const url = new URL(request.url);
  const query = (url.searchParams.get("q") || "").trim();
  const lang = url.searchParams.get("lang") === "en" ? "en" : "ru";
  if (query.length < 2 || query.length > 180) {
    throw new HttpError(400, "Поисковый запрос должен содержать от 2 до 180 символов");
  }
  const api = new URL("https://" + lang + ".wikipedia.org/w/api.php");
  api.searchParams.set("action", "query");
  api.searchParams.set("list", "search");
  api.searchParams.set("srsearch", query);
  api.searchParams.set("srlimit", "3");
  api.searchParams.set("prop", "extracts");
  api.searchParams.set("exintro", "1");
  api.searchParams.set("explaintext", "1");
  api.searchParams.set("exchars", "5000");
  api.searchParams.set("format", "json");
  api.searchParams.set("origin", "*");
  const response = await fetch(api.toString(), {
    headers: { "Accept": "application/json", "User-Agent": "Mini-AI-Knowledge/2.0" },
    cf: { cacheTtl: 300 }
  });
  if (!response.ok) throw new HttpError(502, "Wikipedia временно недоступна");
  const payload = await response.json();
  const pages = payload && payload.query && Array.isArray(payload.query.search)
    ? payload.query.search : [];
  const results = await Promise.all(pages.slice(0, 3).map(async page => {
    const title = String(page.title || "");
    if (!title) return null;
    const fallbackText = String(page.snippet || "")
      .replace(/<[^>]*>/g, " ").replace(/&quot;/g, '"')
      .replace(/&#039;/g, "'").replace(/&amp;/g, "&").trim();
    const fallbackUrl = "https://" + lang + ".wikipedia.org/wiki/" +
      encodeURIComponent(title.replace(/ /g, "_"));
    try {
      const summaryUrl = "https://" + lang + ".wikipedia.org/api/rest_v1/page/summary/" +
        encodeURIComponent(title.replace(/ /g, "_"));
      const summaryResponse = await fetch(summaryUrl, {
        headers: { "Accept": "application/json", "User-Agent": "Mini-AI-Knowledge/2.0" },
        cf: { cacheTtl: 300 }
      });
      if (summaryResponse.ok) {
        const summary = await summaryResponse.json();
        return {
          pageid: page.pageid,
          title: String(summary.title || title),
          text: String(summary.extract || fallbackText).slice(0, 5000),
          url: summary.content_urls && summary.content_urls.desktop
            ? summary.content_urls.desktop.page : fallbackUrl,
          source: "Wikipedia"
        };
      }
    } catch { /* используем поисковый фрагмент, если API краткого описания недоступно */ }
    return { pageid: page.pageid, title, text: fallbackText, url: fallbackUrl, source: "Wikipedia" };
  }));
  return json({ results: results.filter(item => item && item.text), source: "Wikipedia", lang });
}

async function trainOnWorker(request) {
  const body = await readJson(request);
  if (!body || typeof body !== "object" || Array.isArray(body)) throw new HttpError(400, "Некорректное тело запроса");
  const model = validateModel(body.model);
  if (typeof body.text !== "string" || Array.from(body.text).length <= model.C) {
    throw new HttpError(400, "Обучающий текст короче контекста модели");
  }
  const chars = Array.from(body.text);
  const steps = body.steps;
  const learningRate = Number(body.learningRate ?? body.model.learningRate ?? 0.025);
  if (!Number.isFinite(learningRate) || learningRate < 0.00001 || learningRate > 0.2) {
    throw new HttpError(400, "learningRate должен быть от 0.00001 до 0.2");
  }
  if (!Number.isInteger(steps) || steps < 1 || steps > 10) {
    throw new HttpError(400, "Серверный пакет должен содержать от 1 до 10 шагов");
  }

  // На бесплатном Workers лимит CPU — 10 мс на запрос.
  // Ограничиваем пакет по размеру сети и числа операций; большие модели
  // могут выполнять только один шаг за запрос или не поддерживаться.
  const opsPerStep = model.V * model.H + model.H * model.inputSize;
  const maxSteps = Math.min(10, Math.floor(200000 / Math.max(1, opsPerStep)));
  if (maxSteps < 1 || steps > maxSteps) {
    throw new HttpError(413, "Эта конфигурация модели слишком тяжёлая для одного бесплатного серверного пакета. Уменьши размеры модели или используй локальное обучение.");
  }

  const tokenIndex = new Map(model.vocab.map((char, index) => [char, index]));
  let loss = 0;
  for (let i = 0; i < steps; i++) loss += trainServerStep(model, chars, tokenIndex, learningRate);
  const result = {
    vocab: model.vocab, C: model.C, E: model.E, H: model.H,
    learningRate,
    Emb: Array.from(model.Emb), W1: Array.from(model.W1),
    b1: Array.from(model.b1), W2: Array.from(model.W2), b2: Array.from(model.b2)
  };
  return json({ model: result, steps, loss: loss / steps });
}


// Эмбеддинги → полносвязный слой с ReLU → выходной слой.
function forward(m, context, temperature) {
  const x = new Float64Array(m.inputSize);

  for (let c = 0; c < m.C; c++) {
    const tokenOffset = context[c] * m.E;
    const inputOffset = c * m.E;
    for (let e = 0; e < m.E; e++) {
      x[inputOffset + e] = m.Emb[tokenOffset + e];
    }
  }

  const hidden = new Float64Array(m.H);
  for (let h = 0; h < m.H; h++) {
    let sum = m.b1[h];
    const offset = h * m.inputSize;
    for (let i = 0; i < m.inputSize; i++) {
      sum += m.W1[offset + i] * x[i];
    }
    hidden[h] = Math.max(0, sum);
  }

  const probabilities = new Float64Array(m.V);
  let maxLogit = -Infinity;

  for (let v = 0; v < m.V; v++) {
    let sum = m.b2[v];
    const offset = v * m.H;
    for (let h = 0; h < m.H; h++) {
      sum += m.W2[offset + h] * hidden[h];
    }
    probabilities[v] = sum / temperature;
    maxLogit = Math.max(maxLogit, probabilities[v]);
  }

  // Стабильный softmax: вычитаем максимальный логит перед exp().
  let total = 0;
  for (let v = 0; v < m.V; v++) {
    probabilities[v] = Math.exp(probabilities[v] - maxLogit);
    total += probabilities[v];
  }
  if (!Number.isFinite(total) || total <= 0) {
    throw new HttpError(422, "Не удалось вычислить вероятности");
  }
  for (let v = 0; v < m.V; v++) probabilities[v] /= total;
  return probabilities;
}

// Выбираем символ пропорционально его вероятности.
function sample(probabilities) {
  let random = Math.random();
  for (let i = 0; i < probabilities.length; i++) {
    random -= probabilities[i];
    if (random <= 0) return i;
  }
  return probabilities.length - 1;
}

async function generate(request) {
  const body = await readJson(request);
  const model = validateModel(body.model);

  const len = body.len === undefined ? 100 : body.len;
  const temperature = body.temp === undefined ? 1 : body.temp;
  const seed = body.seed === undefined ? "" : body.seed;

  if (!Number.isInteger(len) || len < 1 || len > 300) {
    throw new HttpError(400, "len должен быть целым числом от 1 до 300");
  }
  if (
    typeof temperature !== "number" || !Number.isFinite(temperature) ||
    temperature < 0.05 || temperature > 5
  ) {
    throw new HttpError(400, "temp должен быть числом от 0.05 до 5");
  }
  if (typeof seed !== "string" || Array.from(seed).length > 4096) {
    throw new HttpError(400, "seed должен быть строкой не длиннее 4096 символов");
  }

  // Не допускаем заведомо чрезмерное число операций в одном запросе.
  const operations = len * model.H * (model.inputSize + model.V);
  if (operations > MAX_OPS) {
    throw new HttpError(413, "Слишком большая вычислительная нагрузка для одного запроса");
  }

  const tokenIndex = new Map(model.vocab.map((char, index) => [char, index]));
  const context = new Array(model.C).fill(0);

  for (const char of Array.from(seed).slice(-model.C)) {
    context.push(tokenIndex.get(char) ?? 0);
    context.shift();
  }

  let text = "";
  for (let step = 0; step < len; step++) {
    const nextToken = sample(forward(model, context, temperature));
    text += model.vocab[nextToken];
    context.push(nextToken);
    context.shift();
  }
  return { text };
}

// Снапшоты хранятся в KV: R2 и банковская карта не нужны.
// Ограничение запроса 20 МБ оставляет запас до лимита одного KV-значения.
async function saveSnapshot(request, env) {
  const userId = userIdFrom(request);
  if (!env.CONFIG) throw new HttpError(503, "KV Namespace CONFIG не настроен");

  const body = await readJson(request);
  if (!body || typeof body !== "object" || Array.isArray(body) ||
      !Object.hasOwn(body, "snapshot")) {
    throw new HttpError(400, "Отсутствует поле snapshot");
  }

  const serialized = JSON.stringify(body.snapshot);
  const bytes = new TextEncoder().encode(serialized);
  if (bytes.byteLength > MAX_BODY) {
    throw new HttpError(413, "Снапшот больше 20 МБ");
  }

  await env.CONFIG.put(`snapshot:${userId}`, serialized);
  return json({ ok: true, size: bytes.byteLength });
}

// Загружаем снапшот конкретного пользователя из KV.
async function loadSnapshot(request, env) {
  const userId = userIdFrom(request);
  if (!env.CONFIG) throw new HttpError(503, "KV Namespace CONFIG не настроен");

  const serialized = await env.CONFIG.get(`snapshot:${userId}`);
  if (serialized === null) throw new HttpError(404, "Снапшот не найден");

  return new Response(serialized, {
    status: 200,
    headers: {
      ...CORS,
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

// Каталог автоматически собирается из JSON-файлов опубликованных GitHub Releases.
// Благодаря этому не нужно вручную поддерживать список моделей в KV.
async function listModels() {
  const response = await fetch(
    "https://api.github.com/repos/smXy-mus/llm/releases?per_page=20",
    {
      headers: {
        "Accept": "application/vnd.github+json",
        "User-Agent": "Mini-AI-Worker",
      },
      cf: { cacheTtl: 900, cacheEverything: true },
    }
  );
  if (!response.ok) throw new HttpError(502, "Не удалось получить каталог GitHub Releases");
  const releases = await response.json();
  if (!Array.isArray(releases)) throw new HttpError(502, "GitHub вернул некорректный список релизов");

  const models = [];
  for (const release of releases) {
    if (!release || release.draft || !Array.isArray(release.assets)) continue;
    for (const asset of release.assets) {
      if (!asset || typeof asset.name !== "string" ||
          !asset.name.toLowerCase().endsWith(".json") ||
          typeof asset.browser_download_url !== "string") continue;
      const rawId = `${release.tag_name || "release"}-${asset.name}`;
      const id = rawId.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").slice(0, 64);
      models.push({
        id,
        name: asset.name.replace(/\.json$/i, "").replace(/[-_]+/g, " "),
        version: release.tag_name || "release",
        url: asset.browser_download_url,
        size: Number(asset.size) || 0,
      });
    }
  }
  return models;
}

async function downloadSharedModel(request, env) {
  const id = new URL(request.url).searchParams.get("id") || "";
  if (!/^[a-z0-9][a-z0-9._-]{0,63}$/i.test(id)) {
    throw new HttpError(400, "Некорректный ID модели");
  }
  const models = await listModels();
  const model = models.find(item => item && item.id === id);
  if (!model || typeof model.url !== "string") {
    throw new HttpError(404, "Модель не найдена в каталоге");
  }
  const prefix = "https://github.com/smXy-mus/llm/releases/download/";
  if (!model.url.startsWith(prefix)) {
    throw new HttpError(400, "Разрешены только файлы GitHub Releases этого проекта");
  }

  const upstream = await fetch(model.url, { redirect: "follow" });
  if (!upstream.ok || !upstream.body) {
    throw new HttpError(502, "Не удалось получить файл модели из GitHub Releases");
  }
  return new Response(upstream.body, {
    status: 200,
    headers: {
      ...CORS,
      "Content-Type": "application/json; charset=utf-8",
      "Content-Disposition": `attachment; filename="${id}.json"`,
      "Cache-Control": "public, max-age=3600",
    },
  });
}

// Фоновое обучение: Cron запускает следующий небольшой пакет раз в минуту.
// Задача хранится в KV, поэтому работа продолжается после закрытия страницы.
async function startBackgroundTraining(request, env) {
  const userId = userIdFrom(request);
  if (!env.CONFIG) throw new HttpError(503, "KV Namespace CONFIG не настроен");
  const body = await readJson(request);
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    throw new HttpError(400, "Некорректное тело запроса");
  }
  const model = validateModel(body.model);
  if (typeof body.text !== "string" || Array.from(body.text).length <= model.C) {
    throw new HttpError(400, "Обучающий текст короче контекста модели");
  }
  if (!Number.isInteger(body.steps) || body.steps < 1 || body.steps > 1000000) {
    throw new HttpError(400, "Количество шагов должно быть от 1 до 1000000");
  }
  const learningRate = Number(body.learningRate ?? body.model.learningRate ?? 0.025);
  if (!Number.isFinite(learningRate) || learningRate < 0.00001 || learningRate > 0.2) {
    throw new HttpError(400, "learningRate должен быть от 0.00001 до 0.2");
  }

  const jobKey = `training:${userId}`;
  const existingRaw = await env.CONFIG.get(jobKey, { cacheTtl: 30 });
  if (existingRaw) {
    try {
      const existing = JSON.parse(existingRaw);
      if (existing.status === "running") {
        throw new HttpError(409, "У тебя уже есть активная фоновая задача. Сначала проверь её статус или останови её.");
      }
    } catch (error) {
      if (error instanceof HttpError) throw error;
    }
  }

  const textKey = `training-text:${userId}`;
  const textBytes = new TextEncoder().encode(body.text).byteLength;
  const serializedModel = JSON.stringify(body.model);
  if (textBytes > MAX_BODY || new TextEncoder().encode(serializedModel).byteLength > MAX_BODY) {
    throw new HttpError(413, "Корпус или модель превышают лимит 20 МБ каждый");
  }

  const now = Date.now();
  const payload = {
    userId, status: "running", textKey, steps: body.steps, learningRate,
    completed: 0, loss: null, model: body.model,
    createdAt: now, updatedAt: now
  };

  // Не дублируем большой корпус в каждом checkpoint: текст неизменяемый,
  // поэтому хранится отдельным KV-значением и читается только при обработке.
  await env.CONFIG.put(textKey, body.text);
  await env.CONFIG.put(jobKey, JSON.stringify(payload));
  return json({ ok: true, status: payload.status, completed: 0, total: payload.steps, createdAt: now });
}

async function getBackgroundTraining(request, env) {
  const userId = userIdFrom(request);
  if (!env.CONFIG) throw new HttpError(503, "KV Namespace CONFIG не настроен");
  const raw = await env.CONFIG.get(`training:${userId}`, { cacheTtl: 30 });
  if (!raw) throw new HttpError(404, "Фоновая задача не найдена");
  const job = JSON.parse(raw);
  const result = {
    status: job.status, completed: job.completed, total: job.steps,
    loss: job.loss, error: job.error || null, updatedAt: job.updatedAt
  };
  if (job.status === "completed") result.model = job.model;
  return json(result);
}

async function cancelBackgroundTraining(request, env) {
  const userId = userIdFrom(request);
  const key = `training:${userId}`;
  if (!env.CONFIG) throw new HttpError(503, "KV Namespace CONFIG не настроен");
  const raw = await env.CONFIG.get(key, { cacheTtl: 30 });
  if (!raw) throw new HttpError(404, "Фоновая задача не найдена");
  const job = JSON.parse(raw);
  if (job.status === "running") {
    job.status = "cancelled";
    job.updatedAt = Date.now();
    await env.CONFIG.put(key, JSON.stringify(job));
    if (job.textKey) await env.CONFIG.delete(job.textKey);
  }
  return json({ ok: true, status: job.status, completed: job.completed, total: job.steps });
}

async function processBackgroundTraining(env) {
  if (!env.CONFIG) return;
  const listed = await env.CONFIG.list({ prefix: "training:", limit: 100 });
  let key = null, job = null;
  for (const entry of listed.keys) {
    const raw = await env.CONFIG.get(entry.name, { cacheTtl: 30 });
    if (!raw) continue;
    try {
      const candidate = JSON.parse(raw);
      if (candidate && candidate.status === "running") {
        key = entry.name;
        job = candidate;
        break;
      }
    } catch { /* пропускаем повреждённую запись */ }
  }
  if (!key || !job) return;

  try {
    // Даём KV время распространить оба ключа после старта задачи.
    if (job.createdAt && Date.now() - job.createdAt < 30000) return;
    const model = validateModel(job.model);
    // Поддерживаем старые задачи с text внутри job и новые — с отдельным textKey.
    const corpus = typeof job.text === "string"
      ? job.text
      : await env.CONFIG.get(job.textKey || `training-text:${job.userId}`, { cacheTtl: 30 });
    if (typeof corpus !== "string") {
      if (job.createdAt && Date.now() - job.createdAt < 5 * 60 * 1000) return;
      throw new Error("Не найден сохранённый корпус фоновой задачи");
    }
    const chars = Array.from(corpus);
    if (chars.length <= model.C) throw new Error("Обучающий текст короче контекста модели");
    // Учитываем и прямой проход, и обратное распространение градиента.
    // На Workers Free CPU-бюджет Cron — 10 мс, поэтому оставляем запас
    // на чтение KV, проверку модели и сериализацию checkpoint.
    const opsPerStep = 3 * (model.V * model.H + model.H * model.inputSize) + model.inputSize;
    const maxOpsPerSlice = 80000;
    if (opsPerStep > maxOpsPerSlice) {
      throw new Error("Модель слишком тяжёлая для бесплатного фонового пакета. Уменьши контекст, embedding, скрытый слой или словарь.");
    }
    const maxBatch = Math.min(5, Math.max(1, Math.floor(maxOpsPerSlice / Math.max(1, opsPerStep))));
    const remaining = Math.max(0, job.steps - job.completed);
    const tokenIndex = new Map(model.vocab.map((char, index) => [char, index]));
    let count = 0, loss = 0;
    const sliceStarted = performance.now();
    // Даже маленькие модели не занимают весь лимит: прекращаем пакет
    // примерно через 4 мс вычислений, чтобы оставить запас до лимита Cron.
    while (count < Math.min(maxBatch, remaining)) {
      loss += trainServerStep(model, chars, tokenIndex, Number(job.learningRate) || 0.025);
      count++;
      if (performance.now() - sliceStarted >= 4) break;
    }

    if (count > 0) {
      job.model = {
        vocab: model.vocab, C: model.C, E: model.E, H: model.H,
        learningRate: Number(job.learningRate) || 0.025,
        Emb: Array.from(model.Emb), W1: Array.from(model.W1),
        b1: Array.from(model.b1), W2: Array.from(model.W2), b2: Array.from(model.b2)
      };
      job.completed += count;
      job.loss = loss / count;
    }

    job.updatedAt = Date.now();
    const completedTextKey = job.completed >= job.steps ? job.textKey : null;
    if (job.completed >= job.steps) {
      job.status = "completed";
      await env.CONFIG.put(`snapshot:${job.userId}`, JSON.stringify({
        model: job.model, corpus, topics: [], photos: [], trainedAt: Date.now()
      }));
      delete job.text;
    }
    // Сначала фиксируем завершённый статус, и только потом удаляем корпус:
    // при сбое записи статуса задача не останется running без исходного текста.
    await env.CONFIG.put(key, JSON.stringify(job));
    if (completedTextKey) await env.CONFIG.delete(completedTextKey);
  } catch (error) {
    job.status = "error";
    job.error = error && error.message ? error.message : "Ошибка фонового обучения";
    job.updatedAt = Date.now();
    await env.CONFIG.put(key, JSON.stringify(job));
  }
}

export default {
  async fetch(request, env, ctx) {
    try {
      if (request.method === "OPTIONS") {
        return new Response(null, { status: 204, headers: CORS });
      }

      const url = new URL(request.url);

      if (url.pathname === "/api/health" && request.method === "GET") {
        return json({ ok: true, ts: Date.now() });
      }
      if (url.pathname === "/api/knowledge/search" && request.method === "GET") {
        return await searchKnowledge(request);
      }
      if (url.pathname === "/api/generate" && request.method === "POST") {
        return json(await generate(request));
      }
      if (url.pathname === "/api/train" && request.method === "POST") {
        return await trainOnWorker(request);
      }
      if (url.pathname === "/api/train/start" && request.method === "POST") {
        return await startBackgroundTraining(request, env);
      }
      if (url.pathname === "/api/train/status" && request.method === "GET") {
        return await getBackgroundTraining(request, env);
      }
      if (url.pathname === "/api/train/cancel" && request.method === "POST") {
        return await cancelBackgroundTraining(request, env);
      }
      if (url.pathname === "/api/save" && request.method === "POST") {
        return await saveSnapshot(request, env);
      }
      if (url.pathname === "/api/load" && request.method === "GET") {
        return await loadSnapshot(request, env);
      }
      if (url.pathname === "/api/models" && request.method === "GET") {
        return json({ models: await listModels() });
      }
      if (url.pathname === "/api/models/download" && request.method === "GET") {
        return await downloadSharedModel(request, env);
      }

      if (url.pathname.startsWith("/api/")) {
        throw new HttpError(404, "API endpoint не найден или метод не поддерживается");
      }
      throw new HttpError(404, "Маршрут не найден");
    } catch (error) {
      const status = error instanceof HttpError ? error.status : 500;
      const message = error instanceof HttpError
        ? error.message
        : "Внутренняя ошибка сервера";
      return json({ error: message }, status);
    }
  },
  async scheduled(controller, env, ctx) {
    await processBackgroundTraining(env);
  },
};
