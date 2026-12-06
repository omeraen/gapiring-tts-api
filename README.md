# Gapi TTS

Локальный OpenAI-совместимый HTTP-сервис синтеза узбекской речи на оригинальном **Gapiring Large v2 FP32**.
FastAPI служит оболочкой над библиотекой `gapiring==0.2.0`, собранной с CUDA-патчами,
без собственного ONNX-рантайма, квантования и FFmpeg.

## Запуск через Docker Compose

Требуется Docker с Compose и NVIDIA GPU. Запуск без CUDA не поддерживается. При первом запуске
скачивается около 1,3 ГБ весов; необходимо достаточно видеопамяти для FP32-модели и её рабочих состояний.

Настройки находятся в `.env` (пример — [`.env.example`](.env.example)). Если файла ещё нет, создайте его
со случайным локальным ключом:

```bash
if [ ! -f .env ]; then
  (umask 077; printf 'TTS_API_KEY=%s\nMAX_INPUT_CHARS=4096\nHOST_PORT=8000\nHF_TOKEN=\n' \
    "$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" > .env)
fi

docker compose up --build -d
docker compose logs -f
```

| Переменная | Назначение |
| --- | --- |
| `TTS_API_KEY` | Обязательный непустой локальный Bearer-ключ без пробелов. Настоящий ключ OpenAI не нужен. |
| `MAX_INPUT_CHARS` | Обязательный максимум символов исходного текста (в примере 4096). |
| `HOST_PORT` | Обязательный для Compose порт на хосте (в примере 8000). |
| `HF_TOKEN` | Необязательный токен Hugging Face с правом чтения для аутентифицированного скачивания модели. |

Порт контейнера публикуется на всех сетевых интерфейсах хоста, поэтому сервис доступен по IP-адресу хоста
при разрешённом сетевом доступе. Для доступа из недоверенных сетей необходимо защитить HTTP-трафик с помощью HTTPS.
Модель загружается один раз, до начала обслуживания запросов,
одним worker'ом Uvicorn. Синтезы выполняются последовательно; HTTP-сервер не блокирует event loop
ONNX-инференсом. При прерывании PCM-потока генератор закрывается, освобождая модель для следующего запроса.

Файлы модели хранятся в постоянном Docker volume `model-cache`. Обычный `docker compose down` не удаляет
volume, поэтому последующий запуск не скачивает веса повторно.

Проверка готовности (после загрузки модели):

```bash
set -a
source .env
set +a

curl -fsS -H "Authorization: Bearer $TTS_API_KEY" \
  "http://127.0.0.1:${HOST_PORT}/health"
```

## API

| Метод | Endpoint | Назначение |
| --- | --- | --- |
| POST | `/v1/audio/speech` | Синтез PCM или WAV |
| GET | `/v1/voices` | Доступные голоса, роли, манеры, модификаторы, звуковые теги, форматы и ограничения |
| GET | `/health` | Готовность модели, точная ревизия и precision |
| GET | `/docs` | Swagger UI (кнопка Authorize для ввода ключа) |

Все три рабочих endpoint'а требуют заголовок `Authorization: Bearer <TTS_API_KEY>`. Swagger и
схема OpenAPI доступны без авторизации, чтобы можно было открыть документацию и ввести ключ.
Неверный или отсутствующий ключ — HTTP 401. Невалидный запрос, в том числе превышение лимита текста,
— HTTP 400 с JSON-объектом `error` в стиле OpenAI. Готовность модели — HTTP 200, отсутствие
готовой модели — HTTP 503 (при сбое первоначальной загрузки сервер не стартует).

### Пример синтеза WAV

После загрузки переменных из `.env`:

```bash
curl --fail-with-body \
  -H "Authorization: Bearer $TTS_API_KEY" \
  -H "Content-Type: application/json" \
  "http://127.0.0.1:${HOST_PORT}/v1/audio/speech" \
  -d '{
    "input": "Assalomu alaykum! Sizga qanday yordam bera olaman?",
    "voice": "f1",
    "role": "assistant",
    "manner": "warm",
    "pause": 0.25,
    "normalize": "literary",
    "response_format": "wav"
  }' --output hello.wav
```

### Поля POST /v1/audio/speech

| Поле | Значение | Обязательность / умолчание |
| --- | --- | --- |
| `model` | `gapiring-large-v2` | По умолчанию |
| `input` | Строка | Обязательное |
| `voice` | `f1` (женский), `m1` (мужской) | Обязательное |
| `role` | `operator`, `assistant`, `assistant_formal`, `narrator`, `emotional` | Обязательное |
| `manner` | Допустимая манера для выбранной роли | Обязательное |
| `pause` | Конечное число от 0 до 10 включительно, секунды | Обязательное |
| `serious` | Boolean, только для `narrator` + `article` / `news` | `false` |
| `hesitant` | Boolean, только для `assistant`, кроме манеры `serious` | `false` |
| `normalize` | `literary`, `conversational` или `null` | Обязательное, включая явный `null` |
| `seed` | Целое число ≥ 0 | `0` |
| `temperature` | Конечное число ≥ 0 | Из `bundle.json` модели (см. `/v1/voices`) |
| `response_format` | `pcm`, `wav` | Обязательное |

Сочетания ролей, манер и модификаторов проверяются штатной функцией `tags_for`. Неподдерживаемые
параметры (например, `speed` или `instructions`) и форматы (например, MP3) отклоняются:
совместимость с OpenAI SDK ограничена приведённым контрактом.

Сначала проверяется длина исходного ввода, затем вызывается нормализатор Gapiring. `normalize: null`
не запускает нормализатор; стандартная обработка токенизатором модели сохраняется. Нормализованный текст
разбивается по границам предложений, частей с пунктуацией и целых слов на фрагменты не длиннее 200
символов для **всех** ролей. Если отдельное неделимое слово или токен длиннее 200 символов, запрос
отклоняется с HTTP 400, а текст не обрезается. Между фрагментами добавляется ровно
`int(pause * 24000)` нулевых сэмплов; паузы в начале и в конце не добавляются.

- **PCM**: `Content-Type: audio/pcm`. Поток сырых signed PCM16 Little Endian сэмплов, 24 000 Гц, mono.
  Нет WAV-заголовка. Чанки отправляются по мере их генерации, без накопления всего аудио.
- **WAV**: `Content-Type: audio/wav`. Полностью сформированный WAV с PCM16, 24 000 Гц, mono и корректным
  размером данных в заголовке. WAV формируется до отправки ответа; для длительного аудио рекомендуется PCM.

## Интеграция с OpenAI SDK

Перед запуском клиентского кода экспортируйте переменные из `.env`, как в примере проверки готовности.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url=f"http://127.0.0.1:{os.environ['HOST_PORT']}/v1",
    api_key=os.environ["TTS_API_KEY"],
)

params = dict(
    model="gapiring-large-v2",
    input="Assalomu alaykum!",
    voice="f1",
    extra_body={
        "role": "assistant",
        "manner": "warm",
        "pause": 0.25,
        "normalize": "literary",
    },
)

# Поток PCM можно передавать аудиоплееру или сохранять на диск.
with client.audio.speech.with_streaming_response.create(
    **params, response_format="pcm"
) as response:
    with open("hello.pcm", "wb") as target:
        for chunk in response.iter_bytes():
            target.write(chunk)

client.audio.speech.create(**params, response_format="wav").write_to_file("hello.wav")
```

OpenAI SDK устанавливается только в клиентском/тестовом окружении, не в Docker-образе сервера.

## Тестирование

Python 3.11, все версии зависимостей зафиксированы в `requirements.txt` (сервер) и
`requirements-dev.txt` (сервер + тесты и SDK).
Тесты используют установленный CUDA-wheel Gapiring; для модульных/HTTP-тестов физическая GPU и веса модели не нужны.

```bash
# Собрать CUDA-wheel (повторять после изменения patches/).
docker build --target gapiring-wheel --output type=local,dest=.wheels .

# Если .venv ещё не существует:
uv venv --python 3.11
uv pip sync --reinstall-package gapiring --python .venv/bin/python requirements-dev.txt

# Проверка CUDA без загрузки модели.
.venv/bin/python -m scripts.check_gapiring_cuda

# Smoke-тест синтеза (при остановленном сервисе).
.venv/bin/python -m scripts.check_gapiring_cuda --smoke

# Модульные/HTTP-тесты с тестовым движком, без скачивания весов.
.venv/bin/python -m pytest -q -m "not integration"

# Интеграционные тесты с уже запущенным Docker-сервисом.
set -a
source .env
set +a
TTS_TEST_BASE_URL="http://127.0.0.1:${HOST_PORT}/v1" .venv/bin/python -m pytest -q -m integration
```

## Оригинальная модель и ограничения библиотеки

- Репозиторий: [islomov/gapi-uz-gapiring-v2](https://huggingface.co/islomov/gapi-uz-gapiring-v2).
- Фиксированная ревизия: [`71708521a1abf11c7c7f207c38b91a5235c0e35f`](https://huggingface.co/islomov/gapi-uz-gapiring-v2/tree/71708521a1abf11c7c7f207c38b91a5235c0e35f).
- Вариант `large`, `precision="full"`. Пропатченный `PocketONNX` загружает только запрошенные FP32-графы;
  отсутствие любого из них приводит к ошибке, fallback в INT8 не допускается.
- В [`gapiring==0.2.0`](https://pypi.org/project/gapiring/0.2.0/) высокоуровневый `Gapiring.stream()`
  не предоставляет `pause` и `temperature`, а штатный разбиитель текста имеет мягкий предел длины.
  Поэтому оболочка вызывает `gapiring.fetch`, `text_front.prepare`, `tags_for` и оригинальный
  `PocketONNX.stream(prepared=True)`, самостоятельно обеспечивая только контракт HTTP, разбиение
  и преобразование аудиоформатов. ONNX-сессии, состояния, кэш голосов и генерация остаются внутри
  установленной библиотеки.

## Лицензия и атрибуция

Gapiring by Gapi (автор репозитория — islomov), адаптация Kyutai Pocket TTS.
Код библиотеки Gapiring — MIT; веса модели и голоса — CC BY 4.0. См.
[оригинальную лицензию](https://huggingface.co/islomov/gapi-uz-gapiring-v2/blob/71708521a1abf11c7c7f207c38b91a5235c0e35f/LICENSE).
