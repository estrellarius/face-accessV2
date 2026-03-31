import threading
import time
import psutil
import cv2
from flask import Flask, render_template, Response, jsonify, request, redirect, url_for

from camera import camera
from recognizer import recognize, register_face
from database import init_db, add_user, get_all_users, delete_user, save_embedding
from logger import get_logger

logger = get_logger(__name__)

app = Flask(__name__)

init_db()
camera.start()

_register_semaphore = threading.Semaphore(1)


def _generate_frames():
    counter = 0
    last_result = {"name": None, "distance": None, "result": "no_face", "coords": None}

    while True:
        frame = camera.get_frame()

        if frame is None:
            time.sleep(0.05)
            continue

        time.sleep(0.04)
        counter += 1

        if counter % 30 == 0:
            last_result = recognize(frame)

        result = last_result
        coords = result.get("coords")

        if coords:
            x, y, w, h = coords
            if result["result"] == "granted":
                color = (0, 255, 0)
            elif result["result"] == "denied":
                color = (0, 0, 255)
            else:
                color = (200, 200, 200)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        if result["name"] and result["name"] != "неизвестный":
            color = (0, 255, 0)
            label = f"{result['name']} {result['distance']}"
        elif result["result"] == "denied":
            color = (0, 0, 255)
            label = f"неизвестный {result['distance']}"
        else:
            color = (200, 200, 200)
            label = ""

        if label and coords:
            x, y, w, h = coords
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        _, jpeg = cv2.imencode(".jpg", frame)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg.tobytes()
            + b"\r\n"
        )


@app.route("/")
def index():
    from database import get_logs
    logs = get_logs(limit=50)
    return render_template("index.html", logs=logs)


@app.route("/users")
def users():
    all_users = get_all_users()
    return render_template("users.html", users=all_users)


@app.route("/video_feed")
def video_feed():
    return Response(
        _generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/health")
def health():
    process = psutil.Process()
    return jsonify({
        "status":        "ok",
        "camera":        camera.get_status(),
        "cpu_percent":   psutil.cpu_percent(interval=0.1),
        "memory_rss_mb": round(process.memory_info().rss / 1024 / 1024, 1),
        "uptime_hours":  round((time.time() - process.create_time()) / 3600, 2)
    })


@app.route("/api/register", methods=["POST"])
def api_register():
    if not _register_semaphore.acquire(blocking=False):
        return jsonify({"error": "Регистрация уже выполняется"}), 429

    try:
        name = request.form.get("name", "").strip()
        file = request.files.get("photo")

        if not name:
            return jsonify({"error": "Имя не указано"}), 400
        if not file:
            return jsonify({"error": "Фото не приложено"}), 400

        import numpy as np
        file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Не удалось прочитать фото"}), 400

        user_id = add_user(name)
        success = register_face(frame, user_id)

        if not success:
            return jsonify({"error": "Лицо не найдено на фото"}), 422

        return redirect(url_for("users"))

    except Exception as e:
        logger.error(f"Ошибка регистрации: {e}")
        return jsonify({"error": str(e)}), 500

    finally:
        _register_semaphore.release()


@app.route("/api/delete_user/<int:user_id>", methods=["POST"])
def api_delete_user(user_id: int):
    delete_user(user_id)
    return redirect(url_for("users"))


@app.route("/api/logs")
def api_logs():
    from database import get_logs
    limit = request.args.get("limit", 50, type=int)
    return jsonify(get_logs(limit=limit))


@app.errorhandler(Exception)
def handle_exception(e):
    logger.error(f"Необработанное исключение: {e}", exc_info=True)
    return jsonify({"error": "Внутренняя ошибка сервера"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)