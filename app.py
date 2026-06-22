import os
import time
import socket
import secrets
import logging
import threading
from datetime import datetime

import cv2
import bcrypt
import numpy as np
import psutil
from flask import (
    Flask, Blueprint, render_template, Response, request,
    redirect, url_for, jsonify, session, send_from_directory
)
from werkzeug.exceptions import HTTPException

import camera
import recognizer
from database import (
    add_user, get_all_users, delete_user, set_user_active,
    save_access_log, get_access_logs, count_decisions_since,
    add_operator, get_operator_by_username, count_operators
)
from logger import get_logger

log = get_logger("app")

# ============================================================
#  Конфигурация
# ============================================================
SNAPSHOT_DIR             = os.environ.get("SNAPSHOT_DIR", os.path.join("data", "snapshots"))
JPEG_QUALITY             = 70   # диплом, 2.4
UNKNOWN_LOG_INTERVAL_SEC = 5    # rate-limit логирования no_face: иначе БД распухнет

# Аутентификация (диплом, 2.4)
AUTH_REQUIRED            = os.environ.get("AUTH_REQUIRED", "1") == "1"
SECRET_KEY               = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
API_TOKEN                = os.environ.get("API_TOKEN")   # опционально для машинных клиентов

os.makedirs(SNAPSHOT_DIR, exist_ok=True)

if AUTH_REQUIRED and not os.environ.get("FLASK_SECRET_KEY"):
    log.warning("FLASK_SECRET_KEY не задан, сессии не переживут перезапуск. "
                "Установите переменную окружения для продакшена.")

# ============================================================
#  Общее состояние (между recognize_loop и HTTP-обработчиками)
# ============================================================
# ВНИМАНИЕ про gunicorn: при preload_app=True + worker_class=sync + workers>1
# фоновый поток recognize_loop стартует только в мастер-процессе и не доступен
# воркерам. Для корректной работы используйте worker_class='gthread', workers=1,
# threads=4 — см. комментарий в gunicorn.conf.py (шаг 8).

_state_lock = threading.Lock()
_current_result = {
    "user_id":      None,
    "full_name":    None,
    "distance":     None,
    "decision":     "no_face",
    "is_stable":    False,
    "coords":       None,
    "inference_ms": None,
    "timestamp":    0.0,
}

_last_unknown_log_time = 0.0
_register_semaphore    = threading.Semaphore(1)   # диплом, 3.2


def _get_current_result():
    with _state_lock:
        return dict(_current_result)


def _set_current_result(result):
    global _current_result
    with _state_lock:
        snapshot = dict(result)
        snapshot["timestamp"] = time.time()
        _current_result = snapshot


# ============================================================
#  Сохранение кадра события и логирование решения
# ============================================================

def _save_snapshot(frame, decision):
    # /data/snapshots/YYYY/MM/DD/HHMMSS_microsec_decision.jpg
    # возвращает путь относительно SNAPSHOT_DIR для построения /snapshots/<...>
    now = datetime.now()
    folder = os.path.join(SNAPSHOT_DIR, now.strftime("%Y/%m/%d"))
    os.makedirs(folder, exist_ok=True)
    filename = f"{now.strftime('%H%M%S')}_{now.microsecond:06d}_{decision}.jpg"
    full_path = os.path.join(folder, filename)
    cv2.imwrite(full_path, frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return os.path.relpath(full_path, SNAPSHOT_DIR).replace(os.sep, "/")


def _maybe_log_decision(result, frame):
    # логируем только стабильные решения. no_face -> 'unknown' с rate-limit
    global _last_unknown_log_time

    raw = result.get("decision")
    if raw == "allowed":
        db_decision = "allowed"
    elif raw == "denied":
        db_decision = "denied"
    elif raw == "no_face":
        now = time.time()
        if now - _last_unknown_log_time < UNKNOWN_LOG_INTERVAL_SEC:
            return
        _last_unknown_log_time = now
        db_decision = "unknown"
    else:
        return   # 'error' и прочие — не логируем

    frame_path = _save_snapshot(frame, db_decision) if frame is not None else None
    save_access_log(
        user_id      = result.get("user_id"),
        decision     = db_decision,
        distance     = result.get("distance"),
        inference_ms = result.get("inference_ms"),
        frame_path   = frame_path,
    )


# ============================================================
#  Фоновый цикл распознавания
# ============================================================

def recognize_loop():
    log.info("Фоновый поток recognize_loop запущен")
    while True:
        try:
            frame = camera.get_frame_for_recognition()
            if frame is None:
                time.sleep(0.1)
                continue

            result = recognizer.recognize(frame)

            # обратная связь к камере для динамического прореживания
            if result.get("inference_ms"):
                camera.report_inference_time(result["inference_ms"])

            # общее состояние для /api/v1/status и оверлея MJPEG
            _set_current_result(result)

            # логируем только стабильные решения (после сглаживания на 2 кадра)
            if result.get("is_stable"):
                _maybe_log_decision(result, frame)

        except Exception:
            log.exception("Ошибка в recognize_loop, продолжаем")

        time.sleep(0.05)


# ============================================================
#  Blueprint 1: main — главная страница, видеопоток, снимки
# ============================================================
main_bp = Blueprint("main", __name__)


def _generate_frames():
    while True:
        frame = camera.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue

        result = _get_current_result()
        coords = result.get("coords") if result.get("is_stable") else None

        if coords:
            x, y, w, h = coords
            decision = result["decision"]
            color, label = None, ""

            if decision == "allowed":
                color = (0, 255, 0)
                label = f"{result.get('full_name') or ''} {result.get('distance')}"
            elif decision == "denied":
                color = (0, 0, 255)
                label = f"unknown {result.get('distance')}"

            if color:
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                if label:
                    cv2.putText(frame, label, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + jpeg.tobytes() + b"\r\n")
        time.sleep(0.05)


@main_bp.route("/")
def index():
    return render_template("index.html", logs=get_access_logs(limit=50))


@main_bp.route("/video_feed")
def video_feed():
    return Response(
        _generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@main_bp.route("/snapshots/<path:filename>")
def snapshots(filename):
    return send_from_directory(SNAPSHOT_DIR, filename)


# ============================================================
#  Blueprint 2: users — список и регистрация сотрудников
# ============================================================
users_bp = Blueprint("users", __name__, url_prefix="/users")


@users_bp.route("/", methods=["GET"])
def list_users():
    return render_template("users.html", users=get_all_users())


@users_bp.route("/", methods=["POST"])
def create_user():
    # POST /users — создание (диплом, 2.4)
    if not _register_semaphore.acquire(blocking=False):
        return jsonify({"code": "busy", "message": "Регистрация уже выполняется"}), 429
    try:
        full_name  = request.form.get("full_name", "").strip()
        department = request.form.get("department", "").strip() or None
        file       = request.files.get("photo")

        if not full_name or not file:
            return jsonify({"code": "bad_request",
                            "message": "ФИО или фото не указаны"}), 400

        data  = file.read()
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"code": "bad_image",
                            "message": "Не удалось прочитать фото"}), 400

        user_id = add_user(full_name, department, photo=data)
        if not recognizer.register_face(frame, user_id):
            delete_user(user_id)
            return jsonify({"code": "no_face",
                            "message": "Лицо не найдено на фото"}), 422

        return redirect(url_for("users.list_users"))
    finally:
        _register_semaphore.release()


@users_bp.route("/<int:user_id>/delete", methods=["POST"])
def delete(user_id):
    delete_user(user_id)
    return redirect(url_for("users.list_users"))


@users_bp.route("/<int:user_id>/disable", methods=["POST"])
def toggle(user_id):
    # POST /users/<id>/disable — блокировка/разблокировка (диплом, 2.4)
    users_map = {u["id"]: u for u in get_all_users()}
    if user_id not in users_map:
        return jsonify({"code": "not_found",
                        "message": f"Пользователь id={user_id} не найден"}), 404
    new_state = not bool(users_map[user_id]["is_active"])
    set_user_active(user_id, new_state)
    return redirect(url_for("users.list_users"))


# ============================================================
#  Blueprint 3: logs — журнал событий
# ============================================================
logs_bp = Blueprint("logs", __name__, url_prefix="/logs")


@logs_bp.route("/", methods=["GET"])
def list_logs():
    limit    = request.args.get("limit", 100, type=int)
    user_id  = request.args.get("user_id", type=int)
    decision = request.args.get("decision")
    since    = request.args.get("from")
    until    = request.args.get("to")

    rows  = get_access_logs(limit, user_id=user_id, decision=decision,
                            since=since, until=until)
    users = get_all_users()
    return render_template("logs.html",
                           logs=rows,
                           users=users,
                           filters={
                               "user_id":  user_id,
                               "decision": decision,
                               "from":     since,
                               "to":       until,
                               "limit":    limit,
                           })


# ============================================================
#  Blueprint 4: api — JSON /api/v1/* (диплом 2.4, 3.2)
# ============================================================
api_bp = Blueprint("api", __name__, url_prefix="/api/v1")


@api_bp.route("/status")
def api_status():
    # текущее состояние распознавания (диплом 2.4)
    return jsonify(_get_current_result())


@api_bp.route("/health")
def api_health():
    # 6 полей по диплому 3.2
    proc = psutil.Process()

    camera_alive = (
        camera.last_frame_time > 0
        and (time.time() - camera.last_frame_time) < camera.WATCHDOG_TIMEOUT
    )
    camera_age = (time.time() - camera.last_frame_time) if camera.last_frame_time else None

    counts = count_decisions_since(3600)
    miss_rate = (counts["unknown"] / counts["total"] * 100) if counts["total"] > 0 else 0.0

    return jsonify({
        "status":            "ok",
        "inference_time_ms": _get_current_result().get("inference_ms"),
        "miss_rate_1h":      round(miss_rate, 1),
        "camera_status":     {
            "alive":          camera_alive,
            "last_frame_age": round(camera_age, 1) if camera_age else None,
        },
        "cpu_percent":   psutil.cpu_percent(interval=0.1),
        "memory_rss_mb": round(proc.memory_info().rss / 1024 / 1024, 1),
        "uptime_hours":  round((time.time() - proc.create_time()) / 3600, 2),
    })


@api_bp.route("/logs")
def api_logs():
    # /api/v1/logs?from=...&to=...&user_id=... (диплом 2.4)
    limit    = request.args.get("limit", 100, type=int)
    user_id  = request.args.get("user_id", type=int)
    decision = request.args.get("decision")
    since    = request.args.get("from")
    until    = request.args.get("to")

    rows = get_access_logs(limit, user_id=user_id, decision=decision,
                           since=since, until=until)
    return jsonify(rows)


@api_bp.route("/recognize", methods=["POST"])
def api_recognize():
    # принимает фото, прогоняет через recognizer (диплом 2.4)
    file = request.files.get("photo")
    if not file:
        return jsonify({"code": "bad_request",
                        "message": "Фото не предоставлено"}), 400

    frame = cv2.imdecode(np.frombuffer(file.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"code": "bad_image",
                        "message": "Не удалось декодировать изображение"}), 400

    result = recognizer.recognize(frame)
    return jsonify({
        "decision":     result["decision"],
        "user_id":      result.get("user_id"),
        "full_name":    result.get("full_name"),
        "distance":     result.get("distance"),
        "inference_ms": result.get("inference_ms"),
    })


@api_bp.route("/users", methods=["POST"])
def api_create_user():
    # TODO в шаге 7: проверка Bearer-токена (диплом 2.4)
    if not _register_semaphore.acquire(blocking=False):
        return jsonify({"code": "busy",
                        "message": "Регистрация уже выполняется"}), 429
    try:
        full_name  = request.form.get("full_name", "").strip()
        department = request.form.get("department", "").strip() or None
        file       = request.files.get("photo")

        if not full_name or not file:
            return jsonify({"code": "bad_request",
                            "message": "ФИО или фото не указаны"}), 400

        data  = file.read()
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"code": "bad_image",
                            "message": "Не удалось прочитать фото"}), 400

        user_id = add_user(full_name, department, photo=data)
        if not recognizer.register_face(frame, user_id):
            delete_user(user_id)
            return jsonify({"code": "no_face",
                            "message": "Лицо не найдено на фото"}), 422

        return jsonify({"id": user_id, "full_name": full_name}), 201
    finally:
        _register_semaphore.release()


# ============================================================
#  Blueprint 5: auth — вход и выход оператора (диплом 2.4)
# ============================================================
auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        op = get_operator_by_username(username)
        if op and bcrypt.checkpw(password.encode("utf-8"),
                                  op["password_hash"].encode("utf-8")):
            session["operator_id"]       = op["id"]
            session["operator_username"] = op["username"]
            log.info(f"Вход оператора: {username}")
            return redirect(request.args.get("next") or url_for("main.index"))

        log.warning(f"Неудачная попытка входа: {username}")
        return render_template("login.html",
                               error="Неверный логин или пароль",
                               username=username), 401

    return render_template("login.html")


@auth_bp.route("/logout", methods=["GET", "POST"])
def logout():
    username = session.get("operator_username")
    session.clear()
    if username:
        log.info(f"Выход оператора: {username}")
    return redirect(url_for("auth.login"))


def _check_auth():
    # before_request hook — проверяет сессию или Bearer-токен
    if not AUTH_REQUIRED:
        return None

    # пропускаем сам /login, /logout и статику
    if request.endpoint in ("auth.login", "auth.logout", "static"):
        return None

    # есть валидная сессия?
    if session.get("operator_id"):
        return None

    # для API можно использовать Bearer-токен из env (для скриптов и тестов)
    if request.path.startswith("/api/"):
        if API_TOKEN:
            auth = request.headers.get("Authorization", "")
            if auth.startswith("Bearer ") and auth[7:] == API_TOKEN:
                return None
        return jsonify({"code":    "unauthorized",
                        "message": "Требуется аутентификация"}), 401

    # HTML-страницы → редирект на /login с сохранением next
    return redirect(url_for("auth.login", next=request.path))


# ============================================================
#  Обработчики ошибок — единый JSON-формат для /api/v1/*
# ============================================================

def _register_error_handlers(app):

    @app.errorhandler(HTTPException)
    def handle_http(e):
        # для API-путей — JSON по формату диплома 2.4: {code, message, details?}
        if request.path.startswith("/api/"):
            return jsonify({
                "code":    e.name.lower().replace(" ", "_"),
                "message": e.description,
            }), e.code
        return e   # для HTML-страниц — стандартная страница Flask

    @app.errorhandler(Exception)
    def handle_uncaught(e):
        # любая необработанная ошибка с полным трейсбеком в лог (диплом 3.2)
        log.exception(f"Необработанное исключение в {request.path}")
        if request.path.startswith("/api/"):
            return jsonify({
                "code":    "internal_error",
                "message": "Внутренняя ошибка сервера",
                "details": str(e),
            }), 500
        return ("Internal Server Error", 500)


# ============================================================
#  Фабрика приложений (диплом 2.4)
# ============================================================

def create_app():
    flask_app = Flask(__name__)
    flask_app.secret_key = SECRET_KEY

    # привязка к gunicorn-логгеру для общего файла (диплом 3.2)
    gunicorn_logger = logging.getLogger("gunicorn.error")
    if gunicorn_logger.handlers:
        flask_app.logger.handlers = gunicorn_logger.handlers
        flask_app.logger.setLevel(gunicorn_logger.level)

    flask_app.register_blueprint(auth_bp)
    flask_app.register_blueprint(main_bp)
    flask_app.register_blueprint(users_bp)
    flask_app.register_blueprint(logs_bp)
    flask_app.register_blueprint(api_bp)

    flask_app.before_request(_check_auth)
    _register_error_handlers(flask_app)
    return flask_app


def _bootstrap_operator():
    # автосоздание первого оператора из env-переменных при пустой БД
    if count_operators() > 0:
        return
    username = os.environ.get("INITIAL_USERNAME")
    password = os.environ.get("INITIAL_PASSWORD")
    if not username or not password:
        log.warning(
            "Нет операторов в БД. Создайте через scripts/create_operator.py "
            "или задайте INITIAL_USERNAME и INITIAL_PASSWORD при первом запуске."
        )
        return
    pw_hash = bcrypt.hashpw(password.encode("utf-8"),
                             bcrypt.gensalt(rounds=12)).decode("utf-8")
    add_operator(username, pw_hash)
    log.info(f"Создан первый оператор: {username}")


app = create_app()
_bootstrap_operator()


# Фоновый поток распознавания.
# APP_NO_AUTOSTART отключает старт для тестов.
if not os.environ.get("APP_NO_AUTOSTART"):
    threading.Thread(target=recognize_loop, daemon=True).start()


if __name__ == "__main__":
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except Exception:
        ip = "127.0.0.1"
    log.info(f"Веб-интерфейс: http://{ip}:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)