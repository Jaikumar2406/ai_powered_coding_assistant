import os

import psycopg2
import psycopg2.extras


class Database:
    def __init__(self) -> None:
        self._conn_string = os.getenv(
            "DATABASE_URL", ""
        )
        self._conn = None

    @property
    def conn(self):
        if self._conn is None or self._conn.closed:
            self._conn = psycopg2.connect(self._conn_string)
            self._conn.autocommit = True
            self._init_tables()
        return self._conn

    def _init_tables(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id SERIAL PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW()
                )
            """)
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversations_session "
                "ON conversations(session_id)"
            )

    def get_history(self, session_id: str, limit: int = 20) -> list[dict[str, str]]:
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                "SELECT role, content FROM conversations "
                "WHERE session_id = %s ORDER BY created_at ASC LIMIT %s",
                (session_id, limit),
            )
            return [{"role": r["role"], "content": r["content"]} for r in cur.fetchall()]

    def save_message(self, session_id: str, role: str, content: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO conversations (session_id, role, content) "
                "VALUES (%s, %s, %s)",
                (session_id, role, content),
            )

    def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            self._conn.close()
