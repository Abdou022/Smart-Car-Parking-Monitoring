import sqlite3
import time

# SQLite is a database that lives in one file and comes with Python.
DB_PATH = "parking.db"
MAX_POINTS = 1000


def now_text():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def text_from(seconds_since_1970):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(seconds_since_1970))


def connect():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    return db


def create_tables():
    with connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS visits (
                id         INTEGER PRIMARY KEY,
                slot_name  TEXT,
                started    TEXT,
                ended      TEXT,
                seconds    INTEGER
            )""")
        db.execute("""
            CREATE TABLE IF NOT EXISTS snapshots (
                id              INTEGER PRIMARY KEY,
                time            TEXT,
                occupied_slots  INTEGER,
                cars            INTEGER
            )""")


def save_visit(slot_name, seconds):
    ended = time.time()
    with connect() as db:
        db.execute(
            "INSERT INTO visits (slot_name, started, ended, seconds) VALUES (?, ?, ?, ?)",
            (slot_name, text_from(ended - seconds), text_from(ended), seconds),
        )


def save_snapshot(occupied_slots, cars):
    with connect() as db:
        db.execute(
            "INSERT INTO snapshots (time, occupied_slots, cars) VALUES (?, ?, ?)",
            (now_text(), occupied_slots, cars),
        )


def read_visits(limit=50):
    with connect() as db:
        rows = db.execute("SELECT * FROM visits ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]


def read_slot_summary():
    with connect() as db:
        rows = db.execute("""
            SELECT slot_name,
                   COUNT(*)            AS visits,
                   ROUND(AVG(seconds)) AS average_seconds,
                   MAX(seconds)        AS longest_seconds
            FROM visits
            GROUP BY slot_name
            ORDER BY slot_name""").fetchall()
    return [dict(row) for row in rows]


def read_snapshots(minutes=0):
    since = text_from(time.time() - minutes * 60) if minutes else ""
    with connect() as db:
        rows = db.execute(
            "SELECT time, occupied_slots, cars FROM snapshots WHERE time >= ? ORDER BY id",
            (since,),
        ).fetchall()
    rows = [dict(row) for row in rows]
    step = len(rows) // MAX_POINTS + 1
    return rows[::step]


def count_rows():
    with connect() as db:
        visits = db.execute("SELECT COUNT(*) FROM visits").fetchone()[0]
        snapshots = db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
    return {"visits": visits, "snapshots": snapshots}
