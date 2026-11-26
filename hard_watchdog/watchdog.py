# hard_watchdog/watchdog.py

"""
Жёсткий watchdog для защиты от зависших CUDA/MLX-инференсов.

Зачем нужен:
    asyncio.wait_for (или любой таймаут на уровне Python) отменяет только
    ОЖИДАНИЕ результата, но не саму работу. Если CUDA/MLX-kernel завис
    навсегда, Python-поток, выполняющий инференс, не может обработать
    никакой таймаут — он застрял внутри вызова драйвера. Единственный
    способ гарантированно освободить GPU — убить процесс на уровне ОС.

Как работает:
    - Отдельный daemon-поток раз в check_interval секунд проверяет,
      не превысил ли текущий инференс hard_timeout.
    - Инференс «взводит» watchdog перед началом и «снимает» после
      (в finally).
    - Если hard_timeout превышен — вызывается os._exit(1). Процесс
      умирает немедленно, оркестратор (Docker/systemd) перезапускает
      сервис.

Почему os._exit, а не sys.exit:
    sys.exit() бросает SystemExit, который может быть перехвачен,
    а finally-блоки могут попытаться обратиться к зависшему CUDA-контексту
    и снова заблокироваться. os._exit завершает процесс сразу, без
    исключений и очистки — это единственное, что работает для зависшего
    CUDA-контекста.

Потокобезопасность:
    task_started() / task_finished() можно вызывать из любого потока.
    Внутреннее состояние защищено threading.Lock.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


class HardWatchdog:
    """
    Сторожевой поток, который убивает процесс, если инференс
    не завершился за hard_timeout секунд.

    Пример:
        watchdog = HardWatchdog(hard_timeout=180.0)
        watchdog.task_started()
        try:
            result = run_inference(...)
        finally:
            watchdog.task_finished()

    Если run_inference зависнет дольше 180 секунд, процесс будет
    завершён через os._exit(1).
    """

    def __init__(
        self,
        hard_timeout: float,
        check_interval: float = 1.0,
        exit_code: int = 1,
    ) -> None:
        """
        Args:
            hard_timeout: Порог в секундах. Если инференс идёт дольше —
                процесс убивается через os._exit(exit_code). Должен быть
                заметно больше нормального времени инференса и любого
                «мягкого» таймаута (например, PROCESS_TIMEOUT).
            check_interval: Как часто проверять (в секундах).
            exit_code: Код выхода процесса при срабатывании watchdog.
                По умолчанию 1. Оркестратор должен перезапускать сервис
                при любом ненулевом коде (Docker restart: unless-stopped,
                systemd Restart=always).
        """
        if hard_timeout <= 0:
            raise ValueError("hard_timeout must be positive")
        if check_interval <= 0:
            raise ValueError("check_interval must be positive")

        self.hard_timeout = hard_timeout
        self.check_interval = check_interval
        self.exit_code = exit_code

        self._started_at: Optional[float] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self._thread = threading.Thread(
            target=self._loop,
            name="hard-watchdog",
            daemon=True,  # не мешает завершению процесса
        )
        self._thread.start()

        logger.debug(
            f"HardWatchdog started: hard_timeout={hard_timeout}s, "
            f"check_interval={check_interval}s, exit_code={exit_code}"
        )

    def task_started(self) -> None:
        """Взводит watchdog. Вызывать перед инференсом."""
        with self._lock:
            self._started_at = time.monotonic()

    def task_finished(self) -> None:
        """Снимает watchdog. Вызывать после инференса (в finally)."""
        with self._lock:
            self._started_at = None

    def stop(self) -> None:
        """
        Останавливает сторожевой поток.

        Обычно не нужен: поток daemon и умрёт вместе с процессом.
        Полезен в тестах, чтобы не оставлять висящие потоки.
        """
        self._stop_event.set()
        self._thread.join(timeout=self.check_interval * 2)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            # Ждём check_interval или сигнала остановки — что раньше.
            self._stop_event.wait(timeout=self.check_interval)
            if self._stop_event.is_set():
                break

            with self._lock:
                started = self._started_at

            if started is None:
                continue

            elapsed = time.monotonic() - started
            if elapsed > self.hard_timeout:
                logger.critical(
                    f"HardWatchdog: task exceeded {self.hard_timeout}s "
                    f"(elapsed {elapsed:.1f}s). Killing process with "
                    f"os._exit({self.exit_code})."
                )
                # Немедленное завершение процесса без исключений и очистки.
                # Это единственный способ освободить зависший CUDA-контекст.
                os._exit(self.exit_code)