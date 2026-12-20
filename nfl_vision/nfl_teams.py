"""NFL teams and simple name detection from titles / descriptions / tracking abbreviations."""
from __future__ import annotations

import re

# (full name, abbreviation, extra aliases)
TEAMS = [
    ("Arizona Cardinals", "ARI", ["cardinals"]), ("Atlanta Falcons", "ATL", ["falcons"]),
    ("Baltimore Ravens", "BAL", ["ravens"]), ("Buffalo Bills", "BUF", ["bills"]),
    ("Carolina Panthers", "CAR", ["panthers"]), ("Chicago Bears", "CHI", ["bears"]),
    ("Cincinnati Bengals", "CIN", ["bengals"]), ("Cleveland Browns", "CLE", ["browns"]),
    ("Dallas Cowboys", "DAL", ["cowboys"]), ("Denver Broncos", "DEN", ["broncos"]),
    ("Detroit Lions", "DET", ["lions"]), ("Green Bay Packers", "GB", ["packers"]),
    ("Houston Texans", "HOU", ["texans"]), ("Indianapolis Colts", "IND", ["colts"]),
    ("Jacksonville Jaguars", "JAX", ["jaguars", "jags"]), ("Kansas City Chiefs", "KC", ["chiefs"]),
    ("Las Vegas Raiders", "LV", ["raiders"]), ("Los Angeles Chargers", "LAC", ["chargers"]),
    ("Los Angeles Rams", "LA", ["rams"]), ("Miami Dolphins", "MIA", ["dolphins"]),
    ("Minnesota Vikings", "MIN", ["vikings"]), ("New England Patriots", "NE", ["patriots", "pats"]),
    ("New Orleans Saints", "NO", ["saints"]), ("New York Giants", "NYG", ["giants"]),
    ("New York Jets", "NYJ", ["jets"]), ("Philadelphia Eagles", "PHI", ["eagles"]),
    ("Pittsburgh Steelers", "PIT", ["steelers"]), ("San Francisco 49ers", "SF", ["49ers", "niners"]),
    ("Seattle Seahawks", "SEA", ["seahawks"]), ("Tampa Bay Buccaneers", "TB", ["buccaneers", "bucs"]),
    ("Tennessee Titans", "TEN", ["titans"]), ("Washington Commanders", "WAS", ["commanders"]),
]
BY_ABBR = {abbr: name for name, abbr, _ in TEAMS}
BY_ABBR["LAR"] = "Los Angeles Rams"
BY_ABBR["WSH"] = "Washington Commanders"


def detect_teams(text: str) -> list[str]:
    """Team full names mentioned in text, in order of first appearance."""
    t = (text or "").lower().replace("_", " ")
    hits = []
    for name, _abbr, aliases in TEAMS:
        pos = [m.start() for a in [name.lower()] + aliases for m in re.finditer(rf"\b{re.escape(a)}\b", t)]
        if pos:
            hits.append((min(pos), name))
    names = [n for _, n in sorted(hits)]
    # a team named right after "vs" / "against" / "at" is the opponent: list it after the others
    opp = set()
    for name, _abbr, aliases in TEAMS:
        for a in [name.lower()] + aliases:
            if re.search(rf"\b(?:vs\.?|versus|against|at)\s+(?:the\s+)?{re.escape(a)}\b", t):
                opp.add(name)
    return [n for n in names if n not in opp] + [n for n in names if n in opp]
