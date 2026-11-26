# hard_watchdog/__init__.py

"""
Hard watchdog для защиты от зависших CUDA/MLX-инференсов.

Публичный API:
    from hard_watchdog import HardWatchdog

    watchdog = HardWatchdog(hard_timeout=180.0)
    watchdog.task_started()
    try:
        ...  # инференс
    finally:
        watchdog.task_finished()
"""

from hard_watchdog.watchdog import HardWatchdog

__all__ = ["HardWatchdog"]
__version__ = "0.1.0"