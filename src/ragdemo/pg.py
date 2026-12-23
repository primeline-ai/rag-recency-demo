"""Postgres cosine search using an HNSW pgvector index."""
import os
from urllib.parse import quote

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

DSN = (
    "postgresql://postgres:"
    f"{quote(os.environ.get('POSTGRES_PASSWORD') or 'demo', safe='')}@127.0.0.1:54329/postgres"
)
EF_SEARCH = 100


class PgIndex:
    def __init__(self, connection: psycopg.Connection, ids: list[str], vectors: np.ndarray):
        self.connection = connection
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(connection)
        # The dedicated demo database is rebuilt atomically for each corpus.
        with connection.transaction():
            connection.execute(
                "CREATE TABLE IF NOT EXISTS docs (id text PRIMARY KEY, embedding vector(1024))"
            )
            connection.execute("TRUNCATE docs")
            connection.execute("DROP INDEX IF EXISTS docs_embedding_hnsw")
            with connection.cursor() as cursor:
                with cursor.copy("COPY docs (id, embedding) FROM STDIN") as copy:
                    for doc_id, vector in zip(ids, vectors, strict=True):
                        copy.write_row((doc_id, vector))
            connection.execute(
                "CREATE INDEX docs_embedding_hnsw ON docs USING hnsw (embedding vector_cosine_ops)"
            )
            connection.execute("ANALYZE docs")
        connection.execute(f"SET hnsw.ef_search = {EF_SEARCH}")
        # Ensure this benchmark exercises the approximate index on a small corpus.
        connection.execute("SET enable_seqscan = off")

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        return self.connection.execute(
            "SELECT id, 1 - (embedding <=> %(query)s) AS score FROM docs "
            "ORDER BY embedding <=> %(query)s LIMIT %(k)s",
            {"query": query_vec, "k": k},
        ).fetchall()

    def versions(self) -> dict[str, str]:
        postgres = self.connection.execute("SHOW server_version").fetchone()[0]
        pgvector = self.connection.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()[0]
        return {"postgres": postgres, "pgvector": pgvector}
