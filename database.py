import sqlite3
import numpy as np
import os
from logger import get_logger

logger = get_logger(__name__)

DB_PATH = os.path.join("data", "face_access.db")


def get_connection():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    logger.info("Инициализация базы данных")
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                name       TEXT    NOT NULL,
                photo      TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                vector     BLOB    NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS logs (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER REFERENCES users(id),
                name       TEXT,
                distance   REAL,
                result     TEXT    NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
    logger.info("База данных готова")


def add_user(name, photo_path=None):
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO users (name, photo) VALUES (?, ?)",
            (name, photo_path)
        )
        conn.commit()
        user_id = cursor.lastrowid
    logger.info(f"Добавлен пользователь: {name} (id={user_id})")
    return user_id


def save_embedding(user_id, vector):
    blob = vector.astype(np.float32).tobytes()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO embeddings (user_id, vector) VALUES (?, ?)",
            (user_id, blob)
        )
        conn.commit()
    logger.debug(f"Эмбеддинг сохранён для user_id={user_id}")


def load_all_embeddings():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT e.id, e.user_id, e.vector, u.name
            FROM embeddings e
            JOIN users u ON u.id = e.user_id
        """).fetchall()

    result = []
    for row in rows:
        vector = np.frombuffer(row["vector"], dtype=np.float32)
        result.append({
            "id":      row["id"],
            "user_id": row["user_id"],
            "name":    row["name"],
            "vector":  vector
        })
    logger.debug(f"Загружено эмбеддингов: {len(result)}")
    return result


def save_log(name, distance, result, user_id=None):
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO logs (user_id, name, distance, result) VALUES (?, ?, ?, ?)",
            (user_id, name, distance, result)
        )
        conn.commit()
    logger.info(f"Лог: {name} | distance={distance} | {result}")


def get_logs(limit=50):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT name, distance, result, created_at
            FROM logs
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,)).fetchall()
    return [dict(row) for row in rows]


def get_all_users():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, name, photo, created_at FROM users ORDER BY name"
        ).fetchall()
    return [dict(row) for row in rows]


def delete_user(user_id):
    with get_connection() as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
    logger.info(f"Пользователь удалён: id={user_id}")