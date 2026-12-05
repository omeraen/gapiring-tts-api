# Gapi TTS — план реализации

**Статус:** план первой реализации и запуска. Документ описывает требуемое решение.

## 1. Цель проекта

Развернуть локальный TTS-сервис для синтеза узбекской речи с помощью оригинального Gapiring Large v2. Запускаем готовую модель FP32, предоставляем OpenAI-совместимый HTTP API и потоковое аудио. FastAPI и Docker — только внешняя оболочка над библиотекой.

| Параметр | Решение |
|---|---|
| Модель | `islomov/gapi-uz-gapiring-v2`, вариант Large v2 |
| Идентификатор в API | `gapiring-large-v2` |
| Веса | Готовые ONNX FP32, 336 млн параметров, около 1,3 ГБ |
| Библиотека | Официальный пакет `gapiring==0.2.0` |
| Выход модели | PCM Float32, 24 000 Гц, mono (массивы NumPy) |
| Выход API | PCM16 Little Endian, 24 000 Гц, mono; либо WAV с PCM16 |
| API | FastAPI, OpenAI-совместимый контракт синтеза речи |
| Развёртывание | Один Docker-сервис, Docker Compose |
| Авторизация | Обязательный локальный API-ключ из `.env` |
| Ограничение запроса | `MAX_INPUT_CHARS=4096`, настраивается через `.env` |
| Максимум на фрагмент | 200 символов для диалоговых ролей |

## 2. Технологический стек

| Технология | Назначение |
|---|---|
| Python 3.11 | Основной язык |
| FastAPI + Pydantic | REST API, схемы и валидация |
| Uvicorn | ASGI-сервер |
| `gapiring==0.2.0` | Официальная библиотека синтеза, токенизации, управления стилем и нормализации текста |
| `onnxruntime` | Зависимость Gapiring для выполнения ONNX-графов |
| NumPy | Обработка и преобразование аудиосэмплов |
| Tokenizers | Зависимость Gapiring для токенизации |
| Hugging Face Hub | Загрузка и кэширование модели средствами Gapiring |
| `wave` (стандартная библиотека Python) | Формирование WAV |
| Docker / Docker Compose | Сборка и локальный запуск |
| OpenAI SDK | Клиентская интеграция и интеграционные тесты |

OpenAI SDK не является зависимостью сервера для инференса и не требует настоящего ключа OpenAI. Фиксируем версию официального пакета и совместимые версии его зависимостей.

## 3. Архитектура

```text
HTTP-клиент / OpenAI SDK
          │
          ▼
FastAPI: авторизация, валидация, управление запросом
          │
          ▼
Нормализация и разбиение текста
          │
          ▼
Gapiring Large v2 FP32
          │
          ▼
Поток Float32 (24 кГц, mono)
          │
          ▼
NumPy: преобразование в PCM16 Little Endian
          │
          ├── pcm: HTTP StreamingResponse
          └── wav: WAV-контейнер с PCM16
```

### 3.1. Оригинальная модель

- Устанавливаем официальный пакет [gapiring 0.2.0](https://pypi.org/project/gapiring/0.2.0/).
- Используем готовый Large v2 с `precision="full"`; без этого параметра библиотека по умолчанию загрузит INT8. Штатная функция загрузки сама получает FP32-графы, токенизатор, конфигурацию и голоса из репозитория [Gapiring v2](https://huggingface.co/islomov/gapi-uz-gapiring-v2). Фиксируем ревизию модели для воспроизводимости.
- Базовый первый тест — штатный вызов `Gapiring("large", precision="full")` и синтез короткой фразы.
- Для API используем уже существующие функции установленного Gapiring. Высокоуровневый `Gapiring.stream()` в версии 0.2.0 не принимает параметры `pause` и `temperature`; для их поддержки можно непосредственно вызывать оригинальные `gapiring.fetch`, `gapiring.engine.PocketONNX`, `tags_for`, `PocketONNX.stream` и штатную функцию `gapiring.text_front.prepare`. Это вызовы готовой библиотеки, а не её адаптация или переписывание. Не создаём собственный цикл ONNX-инференса и не подменяем методы библиотеки.
- Загружаем один экземпляр модели при старте сервиса и пользуемся штатным управлением состояниями и кэшами. Модельные файлы сохраняются в Docker volume с кэшем Hugging Face, поэтому при пересоздании контейнера не требуется повторное скачивание.
- Если обнаружим ограничение или ошибку оригинального Gapiring, документируем её. Самостоятельно не исправляем рантайм и не добавляем оптимизации.

## 4. Контракт HTTP API

### 4.1. Endpoints

| Метод | Endpoint | Назначение |
|---|---|---|
| POST | `/v1/audio/speech` | Синтез речи, включая потоковый PCM |
| GET | `/v1/voices` | Голоса, роли, манеры и допустимые настройки |
| GET | `/health` | Проверка готовности модели |
| GET | `/docs` | Swagger UI |

### 4.2. Авторизация

В `.env` задаётся обязательный `TTS_API_KEY`. Запросы к API передают ключ в заголовке:

```http
Authorization: Bearer <TTS_API_KEY>
```

При отсутствии или неверном ключе возвращаем HTTP `401`. В Swagger доступна Bearer-авторизация.

### 4.3. POST /v1/audio/speech

Тело запроса — JSON.

| Параметр | Тип / значения | Назначение | По умолчанию |
|---|---|---|---|
| `model` | string | Фиксированная модель | `gapiring-large-v2` |
| `input` | string | Текст | **Обязательный** |
| `voice` | `f1`, `m1` | Голос | **Обязательный** |
| `role` | string | Роль говорящего | **Обязательный** |
| `manner` | string | Манера речи | **Обязательный** |
| `pause` | number | Пауза между фрагментами, секунды | **Обязательный** |
| `serious` | boolean | Серьёзная интонация диктора | `false` |
| `hesitant` | boolean | Естественные запинки в речи | `false` |
| `normalize` | `literary`, `conversational`, `null` | Нормализация текста | **Обязательный** |
| `seed` | integer | Начальное значение генератора случайных чисел | `0` |
| `temperature` | number | Вариативность генерации | Из конфигурации модели (0.3) |
| `response_format` | `pcm`, `wav` | Формат ответа | **Обязательный** |

Проверяем параметры и допустимые сочетания до начала синтеза. `pause`, `seed` и `temperature` — неотрицательные значения.

### 4.4. Роли, манеры и модификаторы

| Роль | Допустимые манеры |
|---|---|
| `operator` | `neutral`, `warm`, `cheerful`, `empathetic`, `calm`, `dictation`, `persuasive`, `brisk`, `serious` |
| `assistant` | `neutral`, `warm`, `cheerful`, `empathetic`, `calm`, `dictation`, `soothing`, `serious` |
| `assistant_formal` | `neutral`, `warm`, `cheerful`, `empathetic`, `calm`, `dictation`, `soothing`, `serious` |
| `narrator` | `book`, `article`, `news`, `tale` |
| `emotional` | `angry`, `upset`, `irritated`, `worried`, `tired`, `sceptical`, `confused`, `hurried`, `joking`, `grateful`, `curious`, `friendly`, `calm`, `elderly` |

- `f1` — женский голос, `m1` — мужской.
- `serious=true` — только для `narrator` с манерой `article` или `news`.
- `hesitant=true` — только для `assistant`, кроме манеры `serious`.
- Звуковые теги в тексте: `[laugh]`, `[pause]`, `[breath]`, `[sigh]`.

### 4.5. GET /v1/voices

Возвращает доступные голоса, роли, манеры, допустимые модификаторы, звуковые теги, режимы нормализации, форматы аудио и ограничения параметров запроса.

### 4.6. GET /health

Проверяет готовность сервиса после загрузки модели.

## 5. Нормализация и разбиение текста

Максимальная длина исходного текста — `MAX_INPUT_CHARS=4096`. При превышении лимита возвращаем HTTP `400`, не обрезая текст.

1. Нормализуем текст средствами Gapiring в выбранном режиме.
2. Разбиваем нормализованный текст на фрагменты до **200 символов** для всех ролей: по знакам препинания, при их отсутствии — по границам целых слов.
3. Последовательно синтезируем фрагменты с одинаковыми параметрами. Между ними добавляем паузу `pause`.

## 6. Аудио и стриминг

| Формат | Ответ |
|---|---|
| `pcm` | Потоковый PCM16 Little Endian, 24 000 Гц, mono через `StreamingResponse` |
| `wav` | Готовый WAV с PCM16, 24 000 Гц, mono |

Для преобразования Float32 в PCM16 используем NumPy, для WAV — стандартный модуль `wave`. FFmpeg не нужен.

## 7. Docker и конфигурация

- `Dockerfile` — Python 3.11 и зависимости сервиса.
- `docker-compose.yml` — один сервис, порт 8000 и постоянный volume для кэша модели.
- `.env.example` — настройки:

```dotenv
TTS_API_KEY=
MAX_INPUT_CHARS=4096
HOST_PORT=8000
```

Запуск: `docker compose up --build`.

## 8. Интеграция с OpenAI SDK

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key=os.environ["TTS_API_KEY"],
)

with client.audio.speech.with_streaming_response.create(
    model="gapiring-large-v2",
    input="Assalomu alaykum!",
    voice="f1",
    response_format="pcm",
    extra_body={
        "role": "assistant",
        "manner": "warm",
        "pause": 0.25,
        "normalize": "literary",
    },
) as response:
    for chunk in response.iter_bytes():
        ...
```

Для готового аудиофайла используем `client.audio.speech.create()` с `response_format="wav"`.

## 9. Лицензия

Код Gapiring — MIT; модель и голоса — CC BY 4.0. [Лицензия](https://huggingface.co/islomov/gapi-uz-gapiring-v2/blob/main/LICENSE).
