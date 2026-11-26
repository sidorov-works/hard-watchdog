# hard-watchdog

Hard watchdog для защиты от зависших CUDA/MLX-инференсов.

## Зачем

`asyncio.wait_for` (или любой таймаут на уровне Python) отменяет только
**ожидание** результата, но не саму работу. Если CUDA/MLX-kernel завис
навсегда, Python-поток, выполняющий инференс, не может обработать
никакой таймаут. Единственный способ гарантированно освободить GPU —
убить процесс на уровне ОС.

`HardWatchdog` — это отдельный daemon-поток, который следит за временем
текущего инференса и вызывает `os._exit(1)`, если оно превысило
`hard_timeout`. Оркестратор (Docker `restart: unless-stopped`,
systemd `Restart=always`) перезапускает сервис.

## Установка

Из git:

```bash
pip install git+https://github.com/your-org/hard-watchdog@v0.1.0
```

Локально (из папки пакета):

```bash
pip install -e .
```

## Использование

```python
from hard_watchdog import HardWatchdog

watchdog = HardWatchdog(hard_timeout=180.0)

def process_task(task):
    watchdog.task_started()
    try:
        return run_inference(task)  # может зависнуть
    finally:
        watchdog.task_finished()
```

Если `run_inference` зависнет дольше 180 секунд, процесс будет
завершён через `os._exit(1)`. `task_finished()` в `finally` гарантирует,
что при нормальном исключении watchdog снимется и ложного убийства
не будет.

## Параметры

| Параметр | По умолчанию | Описание |
|---|---|---|
| `hard_timeout` | (обязателен) | Порог в секундах. Должен быть заметно больше нормального времени инференса и «мягкого» таймаута (`PROCESS_TIMEOUT`). |
| `check_interval` | `1.0` | Как часто проверять (в секундах). |
| `exit_code` | `1` | Код выхода при срабатывании. |

## Важно

- **`HARD_TIMEOUT` > `PROCESS_TIMEOUT`.** Иначе watchdog будет убивать
  сервис на нормальных, но медленных задачах.
- **Оркестратор должен перезапускать сервис.** Без этого `os._exit(1)`
  просто убьёт сервис навсегда.
- **Теряется текущая задача и in-memory очередь.** Если очередь в Redis —
  потеряется только текущая задача.

## Лицензия

MIT


## Как подключить к сервисам

В `requirements.cuda.txt` (и `requirements.txt` для Mac) каждого сервиса:

```
hard-watchdog @ git+https://github.com/your-org/hard-watchdog@v0.1.0
```

Или локально, если пакет лежит в монорепо (`libs/hard_watchdog/`):

```
-e ../libs/hard_watchdog
```

В коде:

```python
from hard_watchdog import HardWatchdog

self.watchdog = HardWatchdog(hard_timeout=config.HARD_TIMEOUT)

# вокруг инференса:
self.watchdog.task_started()
try:
    result = ...
finally:
    self.watchdog.task_finished()
```

В `config.py`:

```python
HARD_TIMEOUT = float(os.getenv("HARD_TIMEOUT", "180.0"))
```

В `.env`:

```bash
HARD_TIMEOUT=180.0
```