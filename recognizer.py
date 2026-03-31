import numpy as np
from deepface import DeepFace
from database import load_all_embeddings, save_log
from logger import get_logger

logger = get_logger(__name__)

MODEL_NAME      = "ArcFace"
DETECTOR        = "opencv"
THRESHOLD       = 0.55
MIN_FACE_SIZE   = 80 * 80


def get_embedding(frame):
    try:
        result = DeepFace.represent(
            img_path          = frame,
            model_name        = MODEL_NAME,
            detector_backend  = DETECTOR,
            enforce_detection = False
        )

        if not result:
            return None, None

        face_area = result[0].get("facial_area", {})
        x = face_area.get("x", 0)
        y = face_area.get("y", 0)
        w = face_area.get("w", 0)
        h = face_area.get("h", 0)

        if w * h < MIN_FACE_SIZE:
            logger.debug(f"Лицо слишком маленькое: {w}x{h} px")
            return None, None

        vector = np.array(result[0]["embedding"], dtype=np.float32)
        return vector, (x, y, w, h)

    except Exception as e:
        logger.error(f"Ошибка извлечения эмбеддинга: {e}")
        return None, None


def cosine_distance(a, b):
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b) + 1e-10)
    return float(1 - np.dot(a_norm, b_norm))


def recognize(frame):
    vector, coords = get_embedding(frame)

    if vector is None:
        return {"name": None, "distance": None, "result": "no_face", "coords": None}

    embeddings = load_all_embeddings()

    if not embeddings:
        logger.warning("База эмбеддингов пуста")
        return {"name": None, "distance": None, "result": "empty_db", "coords": coords}

    best_name     = None
    best_user_id  = None
    best_distance = float("inf")

    for entry in embeddings:
        dist = cosine_distance(vector, entry["vector"])
        if dist < best_distance:
            best_distance = dist
            best_name     = entry["name"]
            best_user_id  = entry["user_id"]

    if best_distance <= THRESHOLD:
        result = "granted"
        logger.info(f"Распознан: {best_name} | distance={best_distance:.3f} | доступ разрешён")
    else:
        best_name    = "unknown"
        best_user_id = None
        result       = "denied"
        logger.info(f"Неизвестный | distance={best_distance:.3f} | доступ запрещён")

    save_log(
        name     = best_name,
        distance = best_distance,
        result   = result,
        user_id  = best_user_id
    )

    return {
        "name":     best_name,
        "distance": round(best_distance, 3),
        "result":   result,
        "coords":   coords
    }


def register_face(frame, user_id):
    from database import save_embedding
    vector, coords = get_embedding(frame)
    if vector is None:
        logger.warning(f"Не удалось получить эмбеддинг для user_id={user_id}")
        return False
    save_embedding(user_id, vector)
    logger.info(f"Эмбеддинг зарегистрирован для user_id={user_id}")
    return True
