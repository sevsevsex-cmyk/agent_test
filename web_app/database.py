import os
import sqlite3
import json
from pathlib import Path
from datetime import datetime


DB_PATH = Path(os.getenv("DB_PATH", str(Path(__file__).parent / "chats.db")))


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS chats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id)
            );

            CREATE TABLE IF NOT EXISTS traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                event TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id)
            );
        """)


def create_chat(title="Новый чат"):
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO chats (title, created_at) VALUES (?, ?)",
            (title, datetime.now().isoformat())
        )
        return cursor.lastrowid


def get_chats():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM chats ORDER BY id DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def rename_chat(chat_id, title):
    with get_connection() as conn:
        conn.execute(
            "UPDATE chats SET title = ? WHERE id = ?",
            (title, chat_id)
        )


def save_message(chat_id, role, content):
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO messages
            (chat_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (chat_id, role, content, datetime.now().isoformat())
        )


def get_messages(chat_id):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? ORDER BY id",
            (chat_id,)
        ).fetchall()
        return [dict(row) for row in rows]


def save_trace(chat_id, event):
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO traces (chat_id, event, created_at)
            VALUES (?, ?, ?)
            """,
            (
                chat_id,
                json.dumps(event, ensure_ascii=False, default=str),
                datetime.now().isoformat()
            )
        )


def get_traces(chat_id):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT event FROM traces WHERE chat_id = ? ORDER BY id",
            (chat_id,)
        ).fetchall()
        return [json.loads(row["event"]) for row in rows]

def init_agent_storage():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS agent_states (
                chat_id INTEGER PRIMARY KEY,
                history TEXT NOT NULL,
                state TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id)
            )
        """)


def save_agent_state(chat_id, history, state):
    with get_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO agent_states
            (chat_id, history, state)
            VALUES (?, ?, ?)
        """, (
            chat_id,
            json.dumps(history, ensure_ascii=False),
            json.dumps(state, ensure_ascii=False)
        ))


def get_agent_state(chat_id):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM agent_states WHERE chat_id = ?",
            (chat_id,)
        ).fetchone()

        if row is None:
            return [], None

        return (
            json.loads(row["history"]),
            json.loads(row["state"])
        )
