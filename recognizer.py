import os
import time
import threading
from collections import deque

import numpy as np
from deepface import DeepFace

from logger import get_logger
from database import load_all_face_vectors, save_face_vector

log = get_logger("recognizer")

# --- параметры (можно переопределить через env) ---
MODEL_NAME       = os.environ.get("FACE_MODEL", "SFace")
DETECTOR         = os.environ.get("FACE_DETECTOR", "opencv")     # SSD по диплому (1.5)
THRESHOLD        = float(os.environ.get("FACE_THRESHOLD", 0.573))
MIN_FACE_PX      = 80          # фильтр минимальной площади лица (диплом, 3.2)
SMOOTHING_WINDOW = 2           # кадров подряд для стабильного решения (диплом, 2.3)
ERROR_WINDOW_SEC = 60          # окно для счётчика ошибок (диплом, 2.3)
ERROR_THRESHOLD  = 10          # порог аварийной тревоги в этом окне

# --- состояние модуля: матрица эталонов в памяти (диплом, 2.3) ---
# _matrix: (N, D) — уже нормированные float32 векторы
# _user_ids / _full_names: списки длины N
_matrix      = None
_user_ids    = []
_full_names  = []
_matrix_lock = threading.Lock()

# Сигнал из app.py: после регистрации нового лица перечитать эталоны (диплом, 2.3)
_reload_event = threading.Event()

# История последних решений для временного сглаживания (диплом, 2.3)
_decision_history = deque(maxlen=SMOOTHING_WINDOW)
_history_lock     = threading.Lock()

# Счётчик ошибок в скользящем окне 60 секунд (диплом, 2.3)
_error_times = deque()


# ============================================================
#  Загрузка и прогрев — выполняются один раз при импорте
# ============================================================

def _load_embeddings():
    # читаем все активные эталоны, нормируем заранее, складываем в матрицу
    global _matrix, _user_ids, _full_names
    entries = load_all_face_vectors(MODEL_NAME)

    if not entries:
        with _matrix_lock:
            _matrix     = None
            _user_ids   = []
            _full_names = []
        log.info("Эталоны не найдены, база пуста")
        return

    vectors = np.stack([e["vector"] for e in entries]).astype(np.float32)
    # Pre-normalize: позже косинусное расстояние сводится к одному matmul
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10
    normalized = vectors / norms

    with _matrix_lock:
        _matrix     = normalized
        _user_ids   = [e["user_id"]   for e in entries]
        _full_names = [e["full_name"] for e in entries]

    log.info(f"Загружено {len(entries)} эталонных векторов в память")


def _warmup():
    # Прогрев модели на синтетическом сером кадре 224x224 (диплом, 2.3)
    # Без него первый реальный кадр висит 5-7 сек на ленивой загрузке весов TF.
    log.info("Прогрев модели...")
    t = time.perf_counter()
    dummy = np.full((224, 224, 3), 128, dtype=np.uint8)
    try:
        DeepFace.represent(
            img_path          = dummy,
            model_name        = MODEL_NAME,
            detector_backend  = DETECTOR,
            enforce_detection = False
        )
        log.info(f"Модель прогрета за {time.perf_counter() - t:.2f} сек")
    except Exception as e:
        log.error(f"Не удалось прогреть модель: {e}")


# ============================================================
#  Внутренняя кухня
# ============================================================

def _register_error():
    # счётчик ошибок за последние ERROR_WINDOW_SEC секунд
    now = time.perf_counter()
    _error_times.append(now)
    cutoff = now - ERROR_WINDOW_SEC
    while _error_times and _error_times[0] < cutoff:
        _error_times.popleft()
    if len(_error_times) > ERROR_THRESHOLD:
        log.critical(
            f"Аварийная ситуация: {len(_error_times)} ошибок за {ERROR_WINDOW_SEC} сек"
        )


def _get_embedding(frame):
    # извлекает один эмбеддинг + bounding box или (None, None)
    try:
        result = DeepFace.represent(
            img_path          = frame,
            model_name        = MODEL_NAME,
            detector_backend  = DETECTOR,
            enforce_detection = False
        )
        if not result:
            return None, None

        face = result[0].get("facial_area", {})
        x = face.get("x", 0)
        y = face.get("y", 0)
        w = face.get("w", 0)
        h = face.get("h", 0)

        # фильтр площади — без него DeepFace при enforce_detection=False вернёт
        # эмбеддинг "стены" или пустого коридора (диплом, 3.2)
        if w * h < MIN_FACE_PX * MIN_FACE_PX:
            return None, None

        vector = np.array(result[0]["embedding"], dtype=np.float32)
        return vector, (x, y, w, h)

    except Exception as e:
        log.exception(f"Ошибка извлечения эмбеддинга: {e}")
        _register_error()
        return None, None


def _process_reload_if_needed():
    if _reload_event.is_set():
        log.info("Получен сигнал перезагрузки эталонов")
        _load_embeddings()
        _reload_event.clear()


def _recognize_raw(frame):
    # сырое распознавание без сглаживания
    t_start = time.perf_counter()
    vector, coords = _get_embedding(frame)
    inference_ms = int((time.perf_counter() - t_start) * 1000)

    if vector is None:
        return {
            "user_id":      None,
            "full_name":    None,
            "distance":     None,
            "decision":     "no_face",
            "coords":       None,
            "inference_ms": inference_ms,
        }

    with _matrix_lock:
        matrix     = _matrix
        user_ids   = list(_user_ids)
        full_names = list(_full_names)

    if matrix is None or matrix.shape[0] == 0:
        # лицо есть, но базе сравнивать не с чем
        return {
            "user_id":      None,
            "full_name":    None,
            "distance":     None,
            "decision":     "denied",
            "coords":       coords,
            "inference_ms": inference_ms,
        }

    # Векторизованное косинусное расстояние одним matmul
    # vec/||vec|| · matrix_normalized.T   →   shape (N,)
    v_norm = vector / (np.linalg.norm(vector) + 1e-10)
    similarities = matrix @ v_norm
    distances    = 1.0 - similarities

    best_idx  = int(np.argmin(distances))
    best_dist = float(distances[best_idx])

    if best_dist <= THRESHOLD:
        return {
            "user_id":      user_ids[best_idx],
            "full_name":    full_names[best_idx],
            "distance":     round(best_dist, 3),
            "decision":     "allowed",
            "coords":       coords,
            "inference_ms": inference_ms,
        }
    else:
        return {
            "user_id":      None,
            "full_name":    None,
            "distance":     round(best_dist, 3),
            "decision":     "denied",
            "coords":       coords,
            "inference_ms": inference_ms,
        }


def _is_history_stable(history):
    # проверка стабильности последних SMOOTHING_WINDOW решений
    if len(history) < SMOOTHING_WINDOW:
        return False

    first = history[0]
    decision = first["decision"]

    # все no_face подряд — стабильное "нет лица"
    if decision == "no_face":
        return all(h["decision"] == "no_face" for h in history)

    # все allowed с одним и тем же user_id
    if decision == "allowed":
        return all(h["decision"] == "allowed" and h["user_id"] == first["user_id"]
                   for h in history)

    # все denied подряд — стабильный отказ
    if decision == "denied":
        return all(h["decision"] == "denied" for h in history)

    return False


# ============================================================
#  Публичный API
# ============================================================

def request_reload():
    # вызывается из app.py после регистрации — сигнал перечитать кеш на след. кадре
    _reload_event.set()


def recognize(frame):
    # вызывается из app.py — нужна функция
    # 1) перезагрузка эталонов если был сигнал
    _process_reload_if_needed()

    # 2) сырое распознавание
    try:
        raw = _recognize_raw(frame)
    except Exception as e:
        log.exception(f"Неожиданная ошибка recognize: {e}")
        _register_error()
        return {
            "user_id":      None,
            "full_name":    None,
            "distance":     None,
            "decision":     "error",
            "is_stable":    False,
            "coords":       None,
            "inference_ms": None,
        }

    # 3) сглаживание: пушим в историю, проверяем стабильность
    with _history_lock:
        _decision_history.append(raw)
        stable = _is_history_stable(list(_decision_history))

    raw["is_stable"] = stable
    return raw


def register_face(frame, user_id):
    # вызывается из app.py при регистрации — нужна функция
    vector, _ = _get_embedding(frame)
    if vector is None:
        log.warning(f"Лицо не найдено при регистрации user_id={user_id}")
        return False

    save_face_vector(user_id, vector, MODEL_NAME)
    log.info(f"Эталон сохранён для user_id={user_id}")
    # подсказка циклу распознавания: на следующем кадре перечитать кеш
    request_reload()
    return True


# ============================================================
#  Инициализация при импорте
# ============================================================
_warmup()
_load_embeddings()
log.info("Модуль распознавания готов")