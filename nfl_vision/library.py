"""Film library: teams, players, games, clips and their insights (SQLite).

Lets users build up film over time - upload their own players, their team,
and recent games - and then see tendencies across every clip.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS teams (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, notes TEXT
);
CREATE TABLE IF NOT EXISTS players (
    id INTEGER PRIMARY KEY, team_id INTEGER REFERENCES teams(id),
    name TEXT NOT NULL, number TEXT, position TEXT
);
CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY, team_id INTEGER REFERENCES teams(id),
    opponent TEXT, game_date TEXT, notes TEXT
);
CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY, game_id INTEGER REFERENCES games(id),
    team_id INTEGER REFERENCES teams(id), label TEXT, kind TEXT,
    source_path TEXT, annotated_path TEXT, team_side TEXT,
    shell TEXT, box INTEGER, rushers INTEGER,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS clip_tracks (
    clip_id INTEGER REFERENCES clips(id), track_id INTEGER,
    player_id INTEGER REFERENCES players(id), PRIMARY KEY (clip_id, track_id)
);
CREATE TABLE IF NOT EXISTS insights (
    id INTEGER PRIMARY KEY, clip_id INTEGER REFERENCES clips(id),
    frame INTEGER, time_s REAL, kind TEXT, severity TEXT, side TEXT,
    message TEXT, track_ids TEXT, x_yd REAL, y_yd REAL
);
"""


class FilmLibrary:
    def __init__(self, db_path: str | Path = "data/film.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(db_path), check_same_thread=False)
        self.con.executescript(SCHEMA)
        self.seed_nfl_teams()

    def seed_nfl_teams(self):
        from .nfl_teams import TEAMS
        self.con.executemany("INSERT OR IGNORE INTO teams(name, notes) VALUES (?, '')", [(t[0],) for t in TEAMS])
        self.con.commit()

    def team_id(self, name: str) -> int | None:
        row = self.con.execute("SELECT id FROM teams WHERE name=?", (name,)).fetchone()
        return row[0] if row else None

    def find_or_add_game(self, team_id: int, opponent: str, game_date: str = "") -> int:
        row = self.con.execute("SELECT id FROM games WHERE team_id=? AND opponent=? AND game_date=?",
                               (team_id, opponent, game_date)).fetchone()
        return row[0] if row else self.add_game(team_id, opponent, game_date)

    # ---- simple CRUD
    def add_team(self, name: str, notes: str = "") -> int:
        cur = self.con.execute("INSERT OR IGNORE INTO teams(name, notes) VALUES (?, ?)", (name, notes))
        self.con.commit()
        if cur.lastrowid and cur.rowcount:
            return cur.lastrowid
        return self.con.execute("SELECT id FROM teams WHERE name=?", (name,)).fetchone()[0]

    def add_player(self, team_id: int, name: str, number: str = "", position: str = "") -> int:
        cur = self.con.execute("INSERT INTO players(team_id, name, number, position) VALUES (?,?,?,?)",
                               (team_id, name, number, position))
        self.con.commit()
        return cur.lastrowid

    def add_game(self, team_id: int, opponent: str, game_date: str, notes: str = "") -> int:
        cur = self.con.execute("INSERT INTO games(team_id, opponent, game_date, notes) VALUES (?,?,?,?)",
                               (team_id, opponent, game_date, notes))
        self.con.commit()
        return cur.lastrowid

    def add_clip(self, team_id: int | None, game_id: int | None, label: str, kind: str,
                 source_path: str, annotated_path: str, team_side: str, summary: dict,
                 insights: pd.DataFrame) -> int:
        cur = self.con.execute(
            "INSERT INTO clips(team_id, game_id, label, kind, source_path, annotated_path, team_side,"
            " shell, box, rushers) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (team_id, game_id, label, kind, source_path, annotated_path, team_side,
             summary.get("shell"), summary.get("box"), summary.get("rushers")))
        clip_id = cur.lastrowid
        if len(insights):
            rows = insights.assign(clip_id=clip_id)[
                ["clip_id", "frame", "time_s", "kind", "severity", "side", "message", "track_ids", "x_yd", "y_yd"]]
            rows.to_sql("insights", self.con, if_exists="append", index=False)
        self.con.commit()
        return clip_id

    def tag_track(self, clip_id: int, track_id: int, player_id: int | None):
        if player_id is None:
            self.con.execute("DELETE FROM clip_tracks WHERE clip_id=? AND track_id=?", (clip_id, track_id))
        else:
            self.con.execute("INSERT OR REPLACE INTO clip_tracks VALUES (?,?,?)", (clip_id, track_id, player_id))
        self.con.commit()

    # ---- queries
    def df(self, sql: str, params=()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.con, params=params)

    def teams(self) -> pd.DataFrame:
        return self.df("SELECT * FROM teams ORDER BY name")

    def players(self, team_id: int | None = None) -> pd.DataFrame:
        if team_id is None:
            return self.df("SELECT p.*, t.name AS team FROM players p LEFT JOIN teams t ON t.id=p.team_id")
        return self.df("SELECT * FROM players WHERE team_id=? ORDER BY CAST(number AS INTEGER)", (team_id,))

    def games(self, team_id: int | None = None) -> pd.DataFrame:
        if team_id is None:
            return self.df("SELECT g.*, t.name AS team FROM games g LEFT JOIN teams t ON t.id=g.team_id ORDER BY game_date DESC")
        return self.df("SELECT * FROM games WHERE team_id=? ORDER BY game_date DESC", (team_id,))

    def clips(self, team_id: int | None = None) -> pd.DataFrame:
        q = ("SELECT c.*, t.name AS team, g.opponent, g.game_date FROM clips c "
             "LEFT JOIN teams t ON t.id=c.team_id LEFT JOIN games g ON g.id=c.game_id")
        if team_id is None:
            return self.df(q + " ORDER BY c.created_at DESC")
        return self.df(q + " WHERE c.team_id=? ORDER BY c.created_at DESC", (team_id,))

    def insights(self, clip_id: int) -> pd.DataFrame:
        return self.df("SELECT * FROM insights WHERE clip_id=? ORDER BY time_s", (clip_id,))

    def team_report(self, team_id: int) -> dict:
        """Tendencies across every clip of a team."""
        clips = self.clips(team_id)
        ins = self.df("SELECT i.*, c.team_side FROM insights i JOIN clips c ON c.id=i.clip_id WHERE c.team_id=?",
                      (team_id,))
        named = self.df(
            "SELECT i.kind, p.name, p.number FROM insights i JOIN clip_tracks ct ON ct.clip_id=i.clip_id "
            "JOIN players p ON p.id=ct.player_id JOIN clips c ON c.id=i.clip_id "
            "WHERE c.team_id=? AND (',' || i.track_ids || ',') LIKE ('%,' || ct.track_id || ',%')",
            (team_id,))
        n = max(len(clips), 1)
        return {
            "n_clips": len(clips),
            "shell_mix": clips["shell"].value_counts(normalize=True).round(2).to_dict() if len(clips) else {},
            "avg_box": float(clips["box"].dropna().mean()) if clips["box"].notna().any() else None,
            "insights_per_clip": (ins["kind"].value_counts() / n).round(2).to_dict() if len(ins) else {},
            "player_mentions": (named.groupby(["name", "number", "kind"]).size().reset_index(name="count")
                                if len(named) else pd.DataFrame()),
            "insights": ins,
        }
