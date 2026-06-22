# Конфигурация Gunicorn для production-запуска в Docker.
#
# ВАЖНО про worker_class:
# Приложение содержит фоновый поток recognize_loop, который держит подключение
# к камере и обновляет общее состояние в памяти (диплом 2.4, 3.2). С sync-воркерами
# и preload_app=True этот поток стартует только в мастер-процессе и НЕ доступен
# форкнутым воркерам — POSIX fork не копирует потоки. Решение: один процесс
# с несколькими внутренними потоками (gthread). recognize_loop, video_feed и
# HTTP-обработчики живут в одном процессе и видят общую память.

bind            = "0.0.0.0:8000"
workers         = 1               # единственный держатель камеры и общего состояния
worker_class    = "gthread"       # потоки внутри одного процесса
threads         = 4               # параллельные HTTP-запросы (видео + API + страницы)
preload_app     = False           # с одним воркером preload не нужен
timeout         = 120             # с запасом на медленные регистрации DeepFace
accesslog       = "-"             # access-лог в stdout (диплом 3.2)
errorlog        = "-"             # error-лог в stderr
capture_output  = True            # перехват stdout/stderr воркера в лог Gunicorn