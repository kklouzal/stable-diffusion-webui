import sqlite3
import threading

import pytest

import app

CSV = "long_hair,0,5000,longhair\nholding_pen,0,900,\nyellow_jacket,0,800,\n1girl,0,90000,\n"


def _fresh_db(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "BOORU_TAG_DB_FILE", tmp_path / "booru.sqlite3")
    monkeypatch.setitem(app._BOORU_SCHEMA_READY, "path", None)
    monkeypatch.setattr(app, "_BOORU_TAG_REFRESH_FAILURE", {"at": 0.0, "error": None})


def test_import_rebuilds_trigram_index_used_by_suggestions(monkeypatch, tmp_path):
    _fresh_db(monkeypatch, tmp_path)
    status = app.import_booru_tag_csv(CSV, {"name": "tags.csv"})
    assert status["ready"] and status["tag_count"] == 4
    with sqlite3.connect(app.BOORU_TAG_DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        # The typo is in the longest token; the other token's substring probe still finds the tag.
        assert "holding_pen" in [row["canonical_name"] for row in app.suggest_booru_replacements(conn, "holdeing_pen")]
        # No token and no beginning survives here; only shared trigrams lead to the tag.
        assert [row["canonical_name"] for row in app.suggest_booru_replacements(conn, "yelow_jaket")] == ["yellow_jacket"]
        assert conn.execute("SELECT rowid FROM aliases_trigram WHERE lookup LIKE '%ngha%'").fetchall()


def test_concurrent_callers_share_one_failed_download(monkeypatch, tmp_path):
    _fresh_db(monkeypatch, tmp_path)
    attempts = []

    def failing_source():
        attempts.append(1)
        raise app.requests.ConnectionError("offline")

    monkeypatch.setattr(app, "fetch_latest_booru_tag_source", failing_source)
    statuses = []
    threads = [threading.Thread(target=lambda: statuses.append(app.ensure_booru_tag_db_ready())) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(attempts) == 1
    assert len(statuses) == 5 and all(status["error"] == "offline" and not status["ready"] for status in statuses)


def test_interrupted_trigram_migration_leaves_no_empty_index(monkeypatch, tmp_path):
    _fresh_db(monkeypatch, tmp_path)
    app.import_booru_tag_csv(CSV, {"name": "tags.csv"})
    with sqlite3.connect(app.BOORU_TAG_DB_FILE) as conn:  # a DB from before the trigram indexes
        conn.execute("DROP TABLE tags_trigram")
        conn.execute("DROP TABLE aliases_trigram")
    monkeypatch.setitem(app._BOORU_SCHEMA_READY, "path", None)

    real_connect = sqlite3.connect

    class _Dies:
        def __init__(self, conn):
            self.conn = conn

        def execute(self, sql, *args):
            if "INSERT INTO aliases_trigram" in sql:
                raise sqlite3.OperationalError("disk I/O error")
            return self.conn.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self.conn, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.conn.close()

    monkeypatch.setattr(app.sqlite3, "connect", lambda *a, **k: _Dies(real_connect(*a, **k)))
    try:
        app.ensure_booru_tag_db_schema()
    except sqlite3.OperationalError:
        pass
    monkeypatch.setattr(app.sqlite3, "connect", real_connect)
    with real_connect(app.BOORU_TAG_DB_FILE) as conn:
        assert not conn.execute("SELECT name FROM sqlite_master WHERE name LIKE '%_trigram'").fetchall()
    app.ensure_booru_tag_db_schema()  # the next start builds both indexes
    with real_connect(app.BOORU_TAG_DB_FILE) as conn:
        assert conn.execute("SELECT rowid FROM tags_trigram WHERE lookup LIKE '%hair%'").fetchall()

def test_empty_import_preserves_previous_tag_database(monkeypatch, tmp_path):
    _fresh_db(monkeypatch, tmp_path)
    previous = app.import_booru_tag_csv(CSV, {"name": "good.csv"})
    with pytest.raises(ValueError, match="no usable tags"):
        app.import_booru_tag_csv("", {"name": "empty.csv"})
    assert app.booru_tag_db_status() == previous


@pytest.mark.parametrize(("chunk", "lookup"), [
    (":3", ":3"),
    ("reverse:1999", "reverse:1999"),
    ("(reverse:1999:1.2)", "reverse:1999"),
    ("(long hair:1.2)", "long_hair"),
    ("((long hair):.9)", "long_hair"),
    ("[long hair]", "long_hair"),
    (r"(:\):1.2)", ":)"),
    (r"(ganyu \(genshin impact\):1.1)", "ganyu_(genshin_impact)"),
    ("(a) and (b)", "(a)_and_(b)"),
])
def test_only_a_round_group_carries_a_weight(chunk, lookup):
    assert app.normalize_prompt_chunk_for_booru(chunk) == lookup
