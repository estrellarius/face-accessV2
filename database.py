import sqlite3
import numpy as np
import os
from logger import get_logger

log = get_logger("database")

DB_PATH = os.environ.get("DB_PATH", os.path.join("data", "face_access.db"))
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def get_conn():
    # вызывается из каждой функции — нужна функция
    # PRAGMA foreign_keys = ON обязательно на каждом соединении (см. диплом, 2.1)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ---------- инициализация схемы ----------

def init_schema():
    conn = get_conn()

    # сотрудники
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name     TEXT NOT NULL,
            department    TEXT,
            photo         BLOB,
            registered_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            is_active     INTEGER DEFAULT 1
        )
    """)

    # эталонные векторы лиц (несколько на сотрудника)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS face_vectors (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL,
            embedding  BLOB NOT NULL,
            model_name TEXT NOT NULL,
            dimension  INTEGER NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
    """)

    # журнал событий
    conn.execute("""
        CREATE TABLE IF NOT EXISTS access_logs (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp    DATETIME DEFAULT CURRENT_TIMESTAMP,
            user_id      INTEGER,
            decision     TEXT NOT NULL,
            distance     REAL,
            inference_ms INTEGER,
            frame_path   TEXT,
            camera_id    INTEGER DEFAULT 1,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
        )
    """)

    # операторы для HTML-входа (диплом, 2.4)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS operators (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # индексы — журнал растёт быстрее всего, фильтры по timestamp и user_id
    conn.execute("CREATE INDEX IF NOT EXISTS idx_access_logs_timestamp ON access_logs(timestamp)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_access_logs_user_id   ON access_logs(user_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_face_vectors_user_id  ON face_vectors(user_id)")

    conn.commit()
    conn.close()
    log.info("База данных готова")


init_schema()


# ---------- users ----------

def add_user(full_name, department=None, photo=None):
    # вызывается из app.py при регистрации — нужна функция
    conn = get_conn()
    cursor = conn.execute(
        "INSERT INTO users (full_name, department, photo) VALUES (?, ?, ?)",
        (full_name, department, photo)
    )
    conn.commit()
    user_id = cursor.lastrowid
    conn.close()
    log.info(f"Добавлен пользователь: {full_name} (id={user_id})")
    return user_id


def get_user(user_id):
    conn = get_conn()
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT id, full_name, department, registered_at, is_active FROM users WHERE id = ?",
        (user_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_users():
    # вызывается из app.py — выдаёт список с количеством эталонов
    conn = get_conn()
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT u.id, u.full_name, u.department, u.registered_at, u.is_active,
               COUNT(fv.id) AS vector_count
        FROM users u
        LEFT JOIN face_vectors fv ON fv.user_id = u.id
        GROUP BY u.id
        ORDER BY u.full_name
    """).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def delete_user(user_id):
    # ON DELETE CASCADE снимет face_vectors сам, ON DELETE SET NULL у логов сохранит историю
    conn = get_conn()
    conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()
    log.info(f"Пользователь удалён: id={user_id}")


def set_user_active(user_id, is_active):
    # для блокировки/разблокировки сотрудника без потери истории (диплом, 2.1)
    conn = get_conn()
    conn.execute(
        "UPDATE users SET is_active = ? WHERE id = ?",
        (1 if is_active else 0, user_id)
    )
    conn.commit()
    conn.close()
    log.info(f"Пользователь id={user_id} {'разблокирован' if is_active else 'заблокирован'}")


# ---------- face_vectors ----------

def save_face_vector(user_id, vector, model_name):
    # вызывается из recognizer.register_face — нужна функция
    blob = vector.astype(np.float32).tobytes()
    conn = get_conn()
    conn.execute(
        "INSERT INTO face_vectors (user_id, embedding, model_name, dimension) VALUES (?, ?, ?, ?)",
        (user_id, blob, model_name, int(vector.shape[0]))
    )
    conn.commit()
    conn.close()


def load_all_face_vectors(model_name=None):
    # вызывается из recognizer при старте и при перезагрузке кеша через threading.Event
    # фильтр по is_active = 1: заблокированных не пускаем
    conn = get_conn()
    conn.row_factory = sqlite3.Row

    sql = """
        SELECT fv.user_id, fv.embedding, fv.model_name, fv.dimension,
               u.full_name, u.is_active
        FROM face_vectors fv
        JOIN users u ON u.id = fv.user_id
        WHERE u.is_active = 1
    """
    params = []
    if model_name:
        sql += " AND fv.model_name = ?"
        params.append(model_name)

    rows = conn.execute(sql, params).fetchall()
    conn.close()

    result = []
    for row in rows:
        result.append({
            "user_id":    row["user_id"],
            "full_name":  row["full_name"],
            "vector":     np.frombuffer(row["embedding"], dtype=np.float32),
            "model_name": row["model_name"],
            "dimension":  row["dimension"],
        })
    return result


# ---------- access_logs ----------

def save_access_log(user_id, decision, distance=None, inference_ms=None,
                    frame_path=None, camera_id=1):
    # вызывается из app.py после каждого распознавания — нужна функция
    # decision: 'allowed' | 'denied' | 'unknown' (см. диплом, 2.1, таблица 2.3)
    conn = get_conn()
    conn.execute("""
        INSERT INTO access_logs (user_id, decision, distance, inference_ms, frame_path, camera_id)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (user_id, decision, distance, inference_ms, frame_path, camera_id))
    conn.commit()
    conn.close()


def get_access_logs(limit=50, user_id=None, decision=None, since=None, until=None):
    # вызывается из app.py + /api/v1/logs с фильтрами from/to/user_id (диплом, 2.4)
    conn = get_conn()
    conn.row_factory = sqlite3.Row

    sql = """
        SELECT log.id, log.timestamp, log.user_id, u.full_name,
               log.decision, log.distance, log.inference_ms,
               log.frame_path, log.camera_id
        FROM access_logs log
        LEFT JOIN users u ON u.id = log.user_id
        WHERE 1=1
    """
    params = []

    if user_id is not None:
        sql += " AND log.user_id = ?"
        params.append(user_id)
    if decision is not None:
        sql += " AND log.decision = ?"
        params.append(decision)
    if since is not None:
        sql += " AND log.timestamp >= ?"
        params.append(since)
    if until is not None:
        sql += " AND log.timestamp <= ?"
        params.append(until)

    sql += " ORDER BY log.timestamp DESC LIMIT ?"
    params.append(limit)

    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def count_decisions_since(seconds=3600):
    # для miss_rate_1h в /api/health (диплом, 3.2)
    conn = get_conn()
    row = conn.execute(f"""
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN decision = 'unknown' THEN 1 ELSE 0 END) AS unknown_count
        FROM access_logs
        WHERE timestamp >= datetime('now', '-{int(seconds)} seconds')
    """).fetchone()
    conn.close()
    return {
        "total":   row[0] or 0,
        "unknown": row[1] or 0,
    }


# ---------- operators (для HTML-входа, диплом 2.4) ----------

def add_operator(username, password_hash):
    conn = get_conn()
    cursor = conn.execute(
        "INSERT INTO operators (username, password_hash) VALUES (?, ?)",
        (username, password_hash)
    )
    conn.commit()
    op_id = cursor.lastrowid
    conn.close()
    log.info(f"Добавлен оператор: {username}")
    return op_id


def get_operator_by_username(username):
    conn = get_conn()
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT id, username, password_hash FROM operators WHERE username = ?",
        (username,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def count_operators():
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) FROM operators").fetchone()[0]
    conn.close()
    return n