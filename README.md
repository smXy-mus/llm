# Mini AI

Браузерная символьная языковая модель с локальным хранением IndexedDB и облачной синхронизацией через Cloudflare Worker, R2 и KV.

## Требования

- Node.js и npm
- Аккаунт Cloudflare
- Wrangler CLI (устанавливается через npm)

## 1. Установка и вход в Cloudflare

```bash
npm install
npm install --save-dev wrangler
npx wrangler login
```

## 2. Создание R2 и KV

Имя R2 bucket должно совпадать с `bucket_name` в `wrangler.toml`:

```bash
npx wrangler r2 bucket create mini-ai-models
```

Создай KV namespace:

```bash
npx wrangler kv namespace create CONFIG
```

Wrangler выведет ID namespace. Открой `wrangler.toml` и замени значение `REPLACE_WITH_KV_NAMESPACE_ID` на этот ID. Binding должен остаться `CONFIG`.

В текущем конфиге R2 binding называется `MODELS`; Worker обращается к нему как `env.MODELS`. Не переименовывай только одну из этих сторон.

## 3. Деплой Worker

Из корня репозитория:

```bash
npx wrangler deploy
```

После деплоя Wrangler покажет URL Worker вида `https://mini-ai.<account>.workers.dev`. Вставь этот URL в поле синхронизации приложения.

## 4. Проверка API

Подставь URL своего Worker:

```bash
curl -i https://<worker-url>/api/health
```

Проверка сохранения и загрузки:

```bash
curl -i -X POST https://<worker-url>/api/save \
  -H "Content-Type: application/json" \
  -H "X-User-Id: test-user-001" \
  --data '{"snapshot":{"corpus":"test","topics":[],"photos":[],"model":null}}'

curl -i https://<worker-url>/api/load \
  -H "X-User-Id: test-user-001"
```

Проверка генерации минимальной моделью:

```bash
curl -i -X POST https://<worker-url>/api/generate \
  -H "Content-Type: application/json" \
  --data '{"model":{"vocab":["a"],"C":1,"E":1,"H":1,"Emb":[0],"W1":[0],"b1":[0],"W2":[0],"b2":[0]},"seed":"a","len":8,"temp":0.8}'
```

## Важное замечание о доступе

Сейчас `X-User-Id` используется как ключ пространства данных, но не как подтверждение личности. Не считай его механизмом аутентификации: перед хранением приватных данных добавь Cloudflare Access или проверку секретного токена на Worker.
