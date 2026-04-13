import numpy as np
from deepface import DeepFace
from database import load_all_embeddings, save_embedding

MODEL_NAME = "SFace"
DETECTOR   = "opencv"
THRESHOLD  = 0.573


def get_embedding(frame):
    # вызывается из recognize() и register_face() — нужна функция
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
        x, y, w, h = face.get("x",0), face.get("y",0), face.get("w",0), face.get("h",0)

        if w * h < 80 * 80:
            return None, None

        vector = np.array(result[0]["embedding"], dtype=np.float32)
        return vector, (x, y, w, h)

    except Exception as e:
        print(f"Ошибка: {e}")
        return None, None


def recognize(frame):
    # вызывается из app.py — нужна функция
    vector, coords = get_embedding(frame)

    if vector is None:
        return {"name": None, "distance": None, "result": "no_face", "coords": None}

    embeddings = load_all_embeddings()
    if not embeddings:
        return {"name": None, "distance": None, "result": "empty_db", "coords": coords}

    best_name, best_user_id, best_dist = None, None, float("inf")

    for entry in embeddings:
        # косинусное расстояние прямо здесь — нигде больше не нужно
        a    = vector / (np.linalg.norm(vector) + 1e-10)
        b    = entry["vector"] / (np.linalg.norm(entry["vector"]) + 1e-10)
        dist = float(1 - np.dot(a, b))

        if dist < best_dist:
            best_dist    = dist
            best_name    = entry["name"]
            best_user_id = entry["user_id"]

    if best_dist <= THRESHOLD:
        print(f"Распознан: {best_name} | distance={best_dist:.3f}")
        return {"name": best_name, "distance": round(best_dist, 3),
                "result": "granted", "coords": coords, "user_id": best_user_id}
    else:
        print(f"Неизвестный | distance={best_dist:.3f}")
        return {"name": "unknown", "distance": round(best_dist, 3),
                "result": "denied", "coords": coords, "user_id": None}


def register_face(frame, user_id):
    # вызывается из app.py — нужна функция
    vector, _ = get_embedding(frame)
    if vector is None:
        print("Лицо не найдено")
        return False
    save_embedding(user_id, vector)
    print(f"Лицо зарегистрировано для user_id={user_id}")
    return True