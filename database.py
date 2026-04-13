import sqlite3
import numpy as np
import os

DB_PATH = os.path.join("data", "face_access.db")
os.makedirs("data", exist_ok=True)

# создаём таблицы при первом запуске
conn = sqlite3.connect(DB_PATH)
conn.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        name       TEXT NOT NULL,
        photo      TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
""")
conn.execute("""
    CREATE TABLE IF NOT EXISTS embeddings (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id    INTEGER NOT NULL,
        vector     BLOB NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
""")
conn.execute("""
    CREATE TABLE IF NOT EXISTS logs (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id    INTEGER,
        name       TEXT,
        distance   REAL,
        result     TEXT NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
""")
conn.commit()
conn.close()
print("База данных готова")


def add_user(name, photo_path=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute(
        "INSERT INTO users (name, photo) VALUES (?, ?)", (name, photo_path)
    )
    conn.commit()
    user_id = cursor.lastrowid
    conn.close()
    print(f"Добавлен пользователь: {name}")
    return user_id


def save_embedding(user_id, vector):
    blob = vector.astype(np.float32).tobytes()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO embeddings (user_id, vector) VALUES (?, ?)", (user_id, blob))
    conn.commit()
    conn.close()


def load_all_embeddings():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT e.user_id, e.vector, u.name
        FROM embeddings e JOIN users u ON u.id = e.user_id
    """).fetchall()
    conn.close()

    result = []
    for row in rows:
        result.append({
            "user_id": row["user_id"],
            "name":    row["name"],
            "vector":  np.frombuffer(row["vector"], dtype=np.float32)
        })
    return result


def save_log(name, distance, result, user_id=None):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO logs (user_id, name, distance, result) VALUES (?, ?, ?, ?)",
        (user_id, name, distance, result)
    )
    conn.commit()
    conn.close()


def get_logs(limit=50):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT name, distance, result, created_at FROM logs ORDER BY created_at DESC LIMIT ?",
        (limit,)
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_all_users():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT id, name, photo, created_at FROM users ORDER BY name").fetchall()
    conn.close()
    return [dict(row) for row in rows]


def delete_user(user_id):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.execute("DELETE FROM embeddings WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()
    print(f"Пользователь удалён: id={user_id}")