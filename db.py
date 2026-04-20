import logging
from typing import Optional, Union, Dict, List, Any
from pathlib import Path
from dotenv import load_dotenv
from contextlib import contextmanager
import os
import yaml
import psycopg2
from psycopg2 import pool, extras
from utils.logger_setup import get_logger


class Database:
    def __init__(self):
        load_dotenv()

        self._config_path = os.getenv('CONFIG_PATH')
        if not self._config_path:
            raise ValueError("config_path cannot be empty")

        self._log_dir = os.getenv('LOG_DIR')
        if not self._log_dir:
            raise ValueError("log_dir cannot be empty")

        with open(self._config_path) as f:
            self._config = yaml.safe_load(f)

        try:
            self._logger = get_logger('database', self._config, self._log_dir)
            self._logger.debug("The database logger was created successfully")
        except Exception as ex:
            logging.basicConfig(level=logging.INFO)
            self._logger = logging.getLogger(__name__)
            self._logger.warning("Error initializing the logger: %s. The default logger has been created", ex)

        self._db_config = {
            'host': os.getenv('DB_HOST', 'localhost'),
            'port': os.getenv('DB_PORT', '5432'),
            'dbname': os.getenv('DB_NAME'),
            'user': os.getenv('DB_USER'),
            'password': os.getenv('DB_PASSWORD'),
        }

        missing = [k for k, v in self._db_config.items() if v is None]
        if missing:
            raise ValueError(f"Missing DB config: {', '.join(missing)}")

        self._pool = None

    def init_pool(self, min_conn: int = 1, max_conn: int = 10):
        try:
            self._pool = pool.SimpleConnectionPool(
                min_conn,
                max_conn,
                **self._db_config
            )
            self._logger.info("Connection pool has been created (min=%d, max=%d)", min_conn, max_conn)
        except psycopg2.Error as ex:
            self._logger.error("Connection pool creation error: %s", ex)
            raise

    @contextmanager
    def get_connection(self):
        conn = None
        if self._pool is None:
            raise RuntimeError("Call init_pool() first")
        try:
            conn = self._pool.getconn()
            yield conn
        except Exception as ex:
            self._logger.error("Error when working with the database: %s", ex)
            if conn:
                conn.rollback()
            raise
        finally:
            if conn:
                self._pool.putconn(conn)

    def init_db(self):
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS sessions (
                        id SERIAL PRIMARY KEY,
                        original_image_path TEXT NOT NULL,
                        result_image_path TEXT NOT NULL,
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        threshold_used REAL
                    )
                """)
            conn.commit()
            self._logger.info("The 'sessions' table is ready")

    def save_record(self, original_path: Union[str, Path], result_path: Union[str, Path], threshold: float):
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("The threshold should be from 0 to 1")
        if not original_path or not result_path:
            raise ValueError("Paths cannot be empty")

        original_path = str(original_path)
        result_path = str(result_path)

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO sessions (original_image_path, result_image_path, threshold_used)
                    VALUES (%s, %s, %s)
                """, (original_path, result_path, threshold))
            conn.commit()
            self._logger.info("Saved record: %s -> %s (threshold=%s)", original_path, result_path, threshold)

    def get_recent_records(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute("""
                    SELECT id, original_image_path, result_image_path, timestamp, threshold_used
                    FROM sessions
                    ORDER BY timestamp DESC
                    LIMIT %s
                """, (limit,))
                rows = cur.fetchall()
        self._logger.debug("Received %s records", len(rows))
        return rows

    def get_record_by_id(self, record_id: int) -> Optional[Dict[str, Any]]:
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute("SELECT * FROM sessions WHERE id = %s", (record_id,))
                return cur.fetchone()

    def delete_old_records(self, days: int = 30) -> int:
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    DELETE FROM sessions
                    WHERE timestamp < NOW() - INTERVAL '%s days'
                """, (days,))
                deleted = cur.rowcount
            conn.commit()
            self._logger.info("Deleted %s records older than %s days", deleted, days)
            return deleted

    def close_pool(self):
        if self._pool:
            self._pool.closeall()
            self._logger.info("The connection pool is closed")

    def __enter__(self):
        self.init_pool()
        self.init_db()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close_pool()
