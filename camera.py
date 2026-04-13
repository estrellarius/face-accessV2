import cv2
import threading
import time

RTSP_URL         = "rtsp://169.254.67.186:554/user=admin_password=tlJwpbo6_channel=0_stream=0&onvif=0.sdp?real_stream"
RECONNECT_DELAYS = [1, 2, 4, 8, 16, 30]
WATCHDOG_TIMEOUT = 15

cap             = None
last_frame      = None
last_frame_time = 0.0
frame_lock      = threading.Lock()


def get_frame():
    # вызывается из app.py — нужна функция
    with frame_lock:
        if last_frame is None:
            return None
        return last_frame.copy()


def capture_loop():
    global cap, last_frame, last_frame_time
    fail_count  = 0
    frame_count = 0

    while True:
        if cap is None or not cap.isOpened():
            # логика подключения прямо здесь — нигде больше не нужна
            for delay in RECONNECT_DELAYS:
                print("Подключение к камере...")
                cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
                if cap.isOpened():
                    print("Камера подключена")
                    fail_count = 0
                    break
                print(f"Не удалось подключиться, повтор через {delay} сек")
                time.sleep(delay)
            continue

        ret, frame = cap.read()

        if not ret:
            fail_count += 1
            if fail_count >= 3:
                print("Поток потерян, переподключение...")
                cap.release()
                cap        = None
                fail_count = 0
            continue

        fail_count   = 0
        frame_count += 1

        if frame_count % 3 != 0:
            continue

        frame = cv2.resize(frame, (640, 480))
        with frame_lock:
            last_frame      = frame
            last_frame_time = time.time()


def watchdog_loop():
    # нужна функция — цель для потока
    global cap
    while True:
        time.sleep(10)
        if last_frame_time == 0:
            continue
        if time.time() - last_frame_time > WATCHDOG_TIMEOUT:
            print("Watchdog: кадров не было, перезапуск камеры")
            if cap:
                cap.release()
                cap = None


threading.Thread(target=capture_loop,  daemon=True).start()
threading.Thread(target=watchdog_loop, daemon=True).start()
print("Камера запущена")