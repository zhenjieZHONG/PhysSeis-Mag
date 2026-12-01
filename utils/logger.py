import logging
import os
from typing import Any


class _Logger:
    """Named multi-stage logger manager writing to both console and log files."""

    def __init__(self):
        self._loggers = {}
        self._active_logger = None
        self._log_dir = None

    def create_logger(self, name: str) -> logging.Logger:
        """Create a logger bound to `_log_dir`."""
        if name in self._loggers:
            raise ValueError(f"Logger '{name}' already exists.")

        if self._log_dir is None:
            raise RuntimeError("Call `set_logdir` before creating a logger.")

        log = logging.getLogger(name)
        log.setLevel(logging.DEBUG)
        log.handlers.clear()
        log.propagate = False

        fmt = logging.Formatter("%(asctime)s:%(name)s:%(levelname)s:%(message)s")
        file_handler = logging.FileHandler(
            os.path.join(self._log_dir, f"{name}.log"), encoding="utf-8"
        )
        stream_handler = logging.StreamHandler()
        file_handler.setFormatter(fmt)
        stream_handler.setFormatter(fmt)
        log.addHandler(file_handler)
        log.addHandler(stream_handler)

        self._loggers[name] = log
        setattr(self, name, log)
        return log

    def set_logdir(self, log_dir: str) -> None:
        """Set log directory once before creating loggers."""
        assert (
            self._log_dir is None and len(self._loggers) == 0
        ), "Log directory can only be initialized once."

        os.makedirs(os.path.abspath(log_dir), exist_ok=True)
        self._log_dir = log_dir

    def set_logger(self, name: str) -> logging.Logger:
        """Activate a logger by name, creating it if needed."""
        if name not in self._loggers:
            self.create_logger(name)
        self._active_logger = name
        return self._loggers[self._active_logger]

    def __getattribute__(self, name: str) -> Any:
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            active = object.__getattribute__(self, "_active_logger")
            loggers = object.__getattribute__(self, "_loggers")
            if active is None:
                raise AttributeError(
                    f"No active logger for attribute '{name}'. Call `set_logger` first."
                )
            return getattr(loggers[active], name)

    def logdir(self) -> str:
        return self._log_dir


logger = _Logger()