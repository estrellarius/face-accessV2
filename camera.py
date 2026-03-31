import cv2
import threading
import time
from logger import get_logger

logger = get_logger(__name__)

RTSP_URL = "rtsp://admin:password@192.168.1.10:554/stream"
FRAME_SKIP = 5        # обрабатывать каждый N-й кадр
RECONNECT_DELAYS = [1, 2, 4, 8, 16, 30]  # секунды между попытками
WATCHDOG_TIMEOUT = 15  # секунд без кадра — считаем поток потерянным


class Camera:
    def __init__(self, url: str = RTSP_URL):
        self.url = url
        self._cap = None
        self._lock = threading.Lock()
        self._last_frame = None
        self._last_frame_time = 0.0
        self._running = False
        self._frame_count = 0

    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._watchdog_loop, daemon=True).start()
        logger.info(f"Камера запущена: {self.url}")

    def stop(self) -> None:
        self._running = False
        if self._cap:
            self._cap.release()
        logger.info("Камера остановлена")

    def get_frame(self):
        with self._lock:
            return self._last_frame.copy() if self._last_frame is not None else None

    def is_alive(self) -> bool:
        if self._last_frame_time == 0:
            return False
        return (time.time() - self._last_frame_time) < WATCHDOG_TIMEOUT

    def get_status(self) -> dict:
        return {
            "alive": self.is_alive(),
            "last_frame_ago": round(time.time() - self._last_frame_time, 1)
            if self._last_frame_time else None
        }

    def _connect(self) -> bool:
        for attempt, delay in enumerate(RECONNECT_DELAYS, start=1):
            logger.info(f"Попытка подключения к камере ({attempt})...")
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                self._cap = cap
                logger.info("Камера подключена успешно")
                return True
            cap.release()
            logger.warning(f"Не удалось подключиться, повтор через {delay} сек")
            time.sleep(delay)
        logger.error("Камера недоступна после всех попыток")
        return False

    def _capture_loop(self) -> None:
        fail_count = 0

        while self._running:
            if self._cap is None or not self._cap.isOpened():
                if not self._connect():
                    time.sleep(30)
                    continue
                fail_count = 0

            ret, frame = self._cap.read()

            if not ret:
                fail_count += 1
                logger.warning(f"Пустой кадр ({fail_count}/3)")
                if fail_count >= 3:
                    logger.error("Поток потерян, переподключение")
                    self._cap.release()
                    self._cap = None
                    fail_count = 0
                continue

            fail_count = 0
            self._frame_count += 1

            if self._frame_count % FRAME_SKIP != 0:
                continue

            frame = cv2.resize(frame, (640, 480))

            with self._lock:
                self._last_frame = frame
                self._last_frame_time = time.time()

    def _watchdog_loop(self) -> None:
        while self._running:
            time.sleep(10)
            if self._last_frame_time == 0:
                continue
            elapsed = time.time() - self._last_frame_time
            if elapsed > WATCHDOG_TIMEOUT:
                logger.error(
                    f"Watchdog: кадров не было {elapsed:.0f} сек, "
                    "принудительный перезапуск"
                )
                if self._cap:
                    self._cap.release()
                    self._cap = None


camera = Camera()