import cv2
import time
import threading
import psutil
import numpy as np
from flask import Flask, render_template, Response, request, redirect, url_for, jsonify

import camera
from recognizer import recognize, register_face
from database import add_user, get_all_users, delete_user, get_logs, save_log

app = Flask(__name__)

# семафор — одна строка, не нужна функция
_register_semaphore = threading.Semaphore(1)

last_result = {"name": None, "distance": None, "result": "no_face", "coords": None}


def recognize_loop():
    # для потока
    global last_result
    while True:
        frame = camera.get_frame()
        if frame is not None:
            result = recognize(frame)
            if result["result"] in ("granted", "denied"):
                save_log(result["name"], result["distance"],
                         result["result"], result.get("user_id"))
            last_result = result
        time.sleep(0.5)


def generate_frames():
    # нужна функция — генератор для Response()
    while True:
        frame = camera.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue

        result = last_result
        coords = result.get("coords")

        if coords:
            x, y, w, h = coords
            color = (0, 255, 0) if result["result"] == "granted" else \
                    (0, 0, 255) if result["result"] == "denied" else (200, 200, 200)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            if result["name"] and result["name"] != "unknown":
                label = f"{result['name']} {result['distance']}"
            elif result["result"] == "denied":
                label = f"unknown {result['distance']}"
            else:
                label = ""

            if label:
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        _, jpeg = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + jpeg.tobytes() + b"\r\n")
        time.sleep(0.05)


@app.route("/")
def index():
    return render_template("index.html", logs=get_logs(50))


@app.route("/users")
def users():
    return render_template("users.html", users=get_all_users())


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/health")
def health():
    proc = psutil.Process()
    return jsonify({
        "status":        "ok",
        "camera_alive":  camera.last_frame_time > 0 and
                         (time.time() - camera.last_frame_time) < camera.WATCHDOG_TIMEOUT,
        "cpu_percent":   psutil.cpu_percent(interval=0.1),
        "memory_rss_mb": round(proc.memory_info().rss / 1024 / 1024, 1),
        "uptime_hours":  round((time.time() - proc.create_time()) / 3600, 2)
    })


@app.route("/api/register", methods=["POST"])
def api_register():
    if not _register_semaphore.acquire(blocking=False):
        return "Регистрация уже выполняется", 429

    try:
        name = request.form.get("name", "").strip()
        file = request.files.get("photo")

        if not name or not file:
            return "Имя или фото не указаны", 400

        frame = cv2.imdecode(np.frombuffer(file.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return "Не удалось прочитать фото", 400

        user_id = add_user(name)
        if not register_face(frame, user_id):
            delete_user(user_id)
            return "Лицо не найдено на фото", 422

        return redirect(url_for("users"))
    finally:
        _register_semaphore.release()


@app.route("/api/delete_user/<int:user_id>", methods=["POST"])
def api_delete_user(user_id):
    delete_user(user_id)
    return redirect(url_for("users"))


threading.Thread(target=recognize_loop, daemon=True).start()

if __name__ == "__main__":
        import socket
        ip = socket.gethostbyname(socket.gethostname())
        print(f"\nВеб-интерфейс доступен по адресу: http://{ip}:5000\n")
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)