"""Small local SQLite index for browsing CivilComments without loading every row."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import tempfile
from collections.abc import Collection
from pathlib import Path
from typing import Any


SPLITS = ("train", "public")
INDEX_VERSION = 1
PAGE_SIZE = 30


def _signature(sources: dict[str, Path]) -> str:
    if set(sources) != set(SPLITS):
        raise ValueError("Comment index requires train and public sources")
    if any("private" in path.name.lower() for path in sources.values()):
        raise ValueError("The private test split is reserved for final evaluation")
    return json.dumps({
        "version": INDEX_VERSION,
        "files": {split: [str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns]
                  for split, path in sources.items()},
    }, sort_keys=True)


def _stored_signature(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        with sqlite3.connect(path) as connection:
            row = connection.execute("SELECT value FROM meta WHERE key = 'signature'").fetchone()
            return row[0] if row else None
    except sqlite3.Error:
        return None


def ensure_index(path: Path, sources: dict[str, Path]) -> None:
    """Build once, then replace atomically if either source file changes."""
    signature = _signature(sources)
    if _stored_signature(path) == signature:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix="web-comments-", suffix=".sqlite",
                                                   dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with sqlite3.connect(temporary) as connection:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("CREATE TABLE comments ("
                               "seq INTEGER PRIMARY KEY, split TEXT NOT NULL, "
                               "comment_id TEXT NOT NULL, text TEXT NOT NULL, toxicity REAL)")
            connection.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            counts: dict[str, int] = {}
            for split in SPLITS:
                count = 0
                with sources[split].open(newline="", encoding="utf-8") as stream:
                    reader = csv.DictReader(stream)
                    if not {"id", "comment_text"} <= set(reader.fieldnames or []):
                        raise ValueError(f"{sources[split]} lacks comment columns")
                    score_column = "target" if "target" in reader.fieldnames else "toxicity"
                    batch = []
                    for row in reader:
                        if not row["comment_text"].strip():
                            continue
                        try:
                            score = float(row[score_column])
                        except (ValueError, TypeError, KeyError):
                            score = None
                        batch.append((split, row["id"], row["comment_text"], score))
                        count += 1
                        if len(batch) == 5000:
                            connection.executemany(
                                "INSERT INTO comments (split, comment_id, text, toxicity) "
                                "VALUES (?, ?, ?, ?)", batch)
                            batch.clear()
                    if batch:
                        connection.executemany(
                            "INSERT INTO comments (split, comment_id, text, toxicity) "
                            "VALUES (?, ?, ?, ?)", batch)
                counts[split] = count
                print(f"Indexed {split}: {count:,} comments", flush=True)
            connection.execute("CREATE INDEX comments_split_seq ON comments(split, seq)")
            connection.execute("CREATE INDEX comments_split_id ON comments(split, comment_id)")
            connection.executemany("INSERT INTO meta (key, value) VALUES (?, ?)",
                                   [("signature", signature), ("counts", json.dumps(counts))])
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_demo_index(path: Path, comments_path: Path) -> None:
    """Index the small, checked-in set of verified demo comments."""
    import hashlib

    raw = comments_path.read_bytes()
    signature = json.dumps({"version": INDEX_VERSION, "demo_sha256":
                            hashlib.sha256(raw).hexdigest()}, sort_keys=True)
    if _stored_signature(path) == signature:
        return
    comments = json.loads(raw)["comments"]
    if not isinstance(comments, list) or not comments:
        raise ValueError("Demo comments must be a nonempty list")
    rows = []
    seen = set()
    for item in comments:
        seq, split, comment_id = item["seq"], item["split"], item["id"]
        content, score = item["text"], item["toxicity"]
        if (type(seq) is not int or seq < 1 or seq in seen or split not in SPLITS or
                not isinstance(comment_id, str) or not comment_id or
                not isinstance(content, str) or not content.strip() or
                type(score) not in (int, float) or not 0 <= score <= 1):
            raise ValueError("Demo comments contain an invalid row")
        seen.add(seq)
        rows.append((seq, split, comment_id, content, score))
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix="web-demo-", suffix=".sqlite",
                                                   dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with sqlite3.connect(temporary) as connection:
            connection.execute("CREATE TABLE comments ("
                               "seq INTEGER PRIMARY KEY, split TEXT NOT NULL, "
                               "comment_id TEXT NOT NULL, text TEXT NOT NULL, toxicity REAL)")
            connection.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            connection.executemany("INSERT INTO comments VALUES (?, ?, ?, ?, ?)", rows)
            connection.execute("CREATE INDEX comments_split_seq ON comments(split, seq)")
            connection.execute("CREATE INDEX comments_split_id ON comments(split, comment_id)")
            counts_by_split = {split: sum(row[1] == split for row in rows)
                               for split in SPLITS}
            connection.executemany("INSERT INTO meta (key, value) VALUES (?, ?)",
                                   [("signature", signature),
                                    ("counts", json.dumps(counts_by_split))])
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def counts(path: Path) -> dict[str, int]:
    with sqlite3.connect(path) as connection:
        row = connection.execute("SELECT value FROM meta WHERE key = 'counts'").fetchone()
        return json.loads(row[0])


def list_comments(path: Path, split: str, query: str = "", after: int = 0,
                  limit: int = PAGE_SIZE,
                  allowed_seqs: Collection[int] | None = None) -> dict[str, Any]:
    if split not in (*SPLITS, "all"):
        raise ValueError("Choose a valid comment group")
    if not isinstance(after, int) or after < 0:
        raise ValueError("Invalid page cursor")
    query = query.strip()
    if len(query) > 100:
        raise ValueError("Search is too long")
    if not 1 <= limit <= 100:
        raise ValueError("Invalid page size")
    if allowed_seqs is not None and not allowed_seqs:
        return {"comments": [], "next_after": None}
    sql = "SELECT seq, comment_id, text, toxicity FROM comments WHERE seq > ?"
    parameters: list[Any] = [after]
    if split != "all":
        sql += " AND split = ?"
        parameters.append(split)
    if allowed_seqs is not None:
        sql += " AND seq IN (" + ",".join("?" for _ in allowed_seqs) + ")"
        parameters.extend(sorted(allowed_seqs))
    if query:
        if query.isdecimal():
            sql += " AND comment_id = ?"
            parameters.append(query)
        else:
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            sql += " AND text LIKE ? ESCAPE '\\'"
            parameters.append(f"%{escaped}%")
    sql += " ORDER BY seq LIMIT ?"
    parameters.append(limit + 1)
    with sqlite3.connect(path) as connection:
        rows = connection.execute(sql, parameters).fetchall()
    page = rows[:limit]
    return {
        "comments": [{"seq": seq, "id": comment_id,
                      "preview": " ".join(content.split())[:140], "toxicity": score}
                     for seq, comment_id, content, score in page],
        "next_after": page[-1][0] if len(rows) > limit else None,
    }


def get_comment(path: Path, seq: int) -> dict[str, Any] | None:
    with sqlite3.connect(path) as connection:
        row = connection.execute(
            "SELECT seq, split, comment_id, text, toxicity FROM comments WHERE seq = ?",
            (seq,),
        ).fetchone()
    if row is None:
        return None
    return {"seq": row[0], "split": row[1], "id": row[2],
            "text": row[3], "toxicity": row[4]}
