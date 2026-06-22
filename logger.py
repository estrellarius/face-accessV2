import logging
import logging.handlers
import os

# Путь к логам можно переопределить через переменную окружения.
# Production по диплому (3.2): LOG_DIR=/var/log/app
# Локально по умолчанию — logs/ рядом с проектом.
LOG_DIR          = os.environ.get("LOG_DIR", "logs")
LOG_FILE         = os.path.join(LOG_DIR, "face_system.log")
LOG_MAX_BYTES    = int(os.environ.get("LOG_MAX_BYTES", 5 * 1024 * 1024))   # 5 МБ
LOG_BACKUP_COUNT = int(os.environ.get("LOG_BACKUP_COUNT", 5))

os.makedirs(LOG_DIR, exist_ok=True)

_configured = False


def _configure_root():
    # настраивает root-логгер один раз, дальше все get_logger(name)
    # наследуют его хендлеры (включая логгеры Flask, werkzeug, gunicorn)
    global _configured
    if _configured:
        return

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Ротация: 5 МБ × 5 файлов = до 25 МБ суммарно, дальше старые удаляются
    file_handler = logging.handlers.RotatingFileHandler(
        LOG_FILE,
        maxBytes    = LOG_MAX_BYTES,
        backupCount = LOG_BACKUP_COUNT,
        encoding    = "utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # В консоль — только INFO и выше, чтобы DEBUG-сообщения не засоряли терминал
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    root.addHandler(file_handler)
    root.addHandler(console_handler)

    # werkzeug по умолчанию логирует каждый HTTP-запрос на INFO — для MJPEG-стрима
    # это сотни строк в минуту. Поднимаем порог до WARNING, чтобы видеть только ошибки.
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    _configured = True


def get_logger(name):
    # вызывается из всех модулей — нужна функция
    _configure_root()
    return logging.getLogger(name)