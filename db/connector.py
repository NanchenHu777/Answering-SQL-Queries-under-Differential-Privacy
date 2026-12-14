"""DuckDB connection used by the TPC-H data loader and R2T experiments."""

import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)


class DuckDBConnector:
    """Manage an embedded DuckDB connection and return query rows."""

    def __init__(self, database_path: str = ":memory:"):
        self.database_path = database_path
        self.conn = None

    def connect(self) -> None:
        import duckdb
        self.conn = duckdb.connect(self.database_path)
        logger.info(f"Connected to DuckDB database {self.database_path}")

    def disconnect(self) -> None:
        if self.conn:
            self.conn.close()
            self.conn = None
            logger.info("Disconnected from DuckDB database")

    def close(self) -> None:
        self.disconnect()

    def execute_query(self, query: str, as_tuples: bool = True) -> List:
        if not self.conn:
            raise RuntimeError("Not connected to database. Call connect() first.")

        cursor = self.conn.cursor()
        try:
            cursor.execute(query)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = cursor.fetchall()
        finally:
            cursor.close()

        if as_tuples:
            return rows
        return [dict(zip(columns, row)) for row in rows]

    def execute_many(self, query: str, data: List[Tuple]) -> int:
        if not self.conn:
            raise RuntimeError("Not connected to database. Call connect() first.")
        self.conn.executemany(query, data)
        return len(data)

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
