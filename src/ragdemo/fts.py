"""SQLite FTS5 keyword index."""
import re
import sqlite3


class FtsIndex:
    def __init__(self, docs: dict[str, str]):
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, text, tokenize='porter unicode61')"
        )
        self.connection.executemany("INSERT INTO docs VALUES (?, ?)", docs.items())

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        tokens = re.findall(r"[^\W_]+", query)
        if not tokens or k <= 0:
            return []
        expression = " OR ".join(f'"{token}"' for token in tokens)
        return self.connection.execute(
            "SELECT id, -bm25(docs) AS score FROM docs "
            "WHERE docs MATCH ? ORDER BY score DESC, id LIMIT ?",
            (expression, k),
        ).fetchall()

    def close(self) -> None:
        self.connection.close()
