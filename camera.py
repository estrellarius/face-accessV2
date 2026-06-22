import os
import time
import threading

import cv2
import numpy as np
from logger import get_logger

log = get_logger("camera")

# ============================================================
#  Конфигурация
# ============================================================
RTSP_URL              = os.environ.get(
    "RTSP_URL",
    "rtsp://169.254.67.186:554/user=admin_password=tlJwpbo6_channel=0_stream=0&onvif=0.sdp?real_stream"
)
RECONNECT_DELAYS      = [1, 2, 4, 8, 16, 30]
WATCHDOG_TIMEOUT      = 15
FRAME_W, FRAME_H      = 640, 480                                              # диплом, 2.2
BLUR_THRESHOLD        = float(os.environ.get("BLUR_THRESHOLD", 80))           # диплом, 2.2
BRIGHTNESS_THRESHOLD  = float(os.environ.get("BRIGHTNESS_THRESHOLD", 80))     # порог активации CLAHE
TARGET_PERIOD_MS      = 350                                                   # диплом, 2.2
MIN_FRAME_SKIP        = 1
MAX_FRAME_SKIP        = 10
INITIAL_FRAME_SKIP    = 3

# ============================================================
#  Состояние модуля
# ============================================================
cap             = None
last_frame      = None       # последний resized BGR-кадр (без CLAHE) — для MJPEG
last_frame_time = 0.0
frame_lock      = threading.Lock()

_frame_skip     = INITIAL_FRAME_SKIP

# CLAHE с тайлами 8x8 (диплом, 2.2). Объект пересоздавать не нужно.
_clahe          = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


# ============================================================
#  Публичный API
# ============================================================

def get_frame():
    # необработанный resized BGR-кадр для MJPEG-стрима
    # вызывается из app.py — нужна функция
    with frame_lock:
        if last_frame is None:
            return None
        return last_frame.copy()


def get_frame_for_recognition():
    # обработанный кадр для recognize() — None если кадр непригоден
    # Конвейер согласно диплому, 2.2:
    #   1) проверка резкости через дисперсию лапласиана (порог 80)
    #   2) CLAHE через канал Y в YCrCb при недостатке освещения
    with frame_lock:
        if last_frame is None:
            return None
        frame = last_frame.copy()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1) фильтр размытия — без него быстрое движение даст ложные срабатывания
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    if variance < BLUR_THRESHOLD:
        log.debug(f"Кадр размыт (variance={variance:.1f}), пропускаем")
        return None

    # 2) CLAHE для тёмных кадров — только канал Y, чтобы не сместить цветовой баланс
    if np.mean(gray) < BRIGHTNESS_THRESHOLD:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = _clahe.apply(ycrcb[:, :, 0])
        frame = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    return frame


def report_inference_time(ms):
    # вызывается из app.py после recognize() — нужна функция
    # подстраиваем _frame_skip под фактическое время инференса (диплом, 2.2):
    # если инференс долгий — реже забираем кадры из камеры, иначе очередь растёт
    global _frame_skip
    if ms is None or ms <= 0:
        return
    if ms > TARGET_PERIOD_MS * 1.3 and _frame_skip < MAX_FRAME_SKIP:
        _frame_skip += 1
        log.debug(f"Инференс {ms} мс выше целевого, прореживание {_frame_skip}")
    elif ms < TARGET_PERIOD_MS * 0.6 and _frame_skip > MIN_FRAME_SKIP:
        _frame_skip -= 1
        log.debug(f"Инференс {ms} мс ниже целевого, прореживание {_frame_skip}")


# ============================================================
#  Потоки захвата и watchdog
# ============================================================

def capture_loop():
    global cap, last_frame, last_frame_time
    fail_count  = 0
    frame_count = 0

    while True:
        if cap is None or not cap.isOpened():
            # логика подключения прямо здесь — нигде больше не нужна
            for delay in RECONNECT_DELAYS:
                log.info("Подключение к камере...")
                cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
                if cap.isOpened():
                    log.info("Камера подключена")
                    fail_count = 0
                    break
                log.warning(f"Не удалось подключиться, повтор через {delay} сек")
                time.sleep(delay)
            continue

        ret, frame = cap.read()

        if not ret:
            fail_count += 1
            if fail_count >= 3:
                log.warning("Поток потерян, переподключение...")
                cap.release()
                cap        = None
                fail_count = 0
            continue

        fail_count   = 0
        frame_count += 1

        # динамическое прореживание (диплом, 2.2)
        if frame_count % _frame_skip != 0:
            continue

        frame = cv2.resize(frame, (FRAME_W, FRAME_H))
        with frame_lock:
            last_frame      = frame
            last_frame_time = time.time()


def watchdog_loop():
    # цель для потока
    global cap
    while True:
        time.sleep(10)
        if last_frame_time == 0:
            continue
        if time.time() - last_frame_time > WATCHDOG_TIMEOUT:
            log.warning("Watchdog: кадров не было, перезапуск камеры")
            if cap:
                cap.release()
                cap = None


# ============================================================
#  Авто-старт (отключается через CAMERA_NO_AUTOSTART=1 для тестов)
# ============================================================
if not os.environ.get("CAMERA_NO_AUTOSTART"):
    threading.Thread(target=capture_loop,  daemon=True).start()
    threading.Thread(target=watchdog_loop, daemon=True).start()
    log.info("Камера запущена")