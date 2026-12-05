import math
import re
import secrets
import sqlite3


def task_for(text):
    patterns = {
        "code": r"```|\b(python|javascript|rust|function|algorithm|debug|sql|code|implement|traceback|programming|compiler)\b",
        "math": r"\b(equation|integral|calculate|derivative|theorem|algebra|solve|arithmetic)\b|\d\s*[+*/=]\s*\d",
        "writing": r"\b(rewrite|draft|essay|poem|edit|summarize|letter|story)\b",
    }
    counts = {task: len(re.findall(pattern, text, re.I)) for task, pattern in patterns.items()}
    return max(counts, key=counts.get) if any(counts.values()) else "general"


class Router:
    """Per-user, per-task pairwise logistic updates anchored to capability scores."""
    def __init__(self, db, experts):
        self.experts = experts
        self.db = sqlite3.connect(db)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS offsets (
                user TEXT, task TEXT, model TEXT, value REAL NOT NULL,
                PRIMARY KEY (user,task,model));
            CREATE TABLE IF NOT EXISTS comparisons (
                id TEXT PRIMARY KEY, user TEXT, task TEXT, a TEXT, b TEXT,
                baseline_gap REAL, winner TEXT);
        """)

    def prior(self, task, model):
        scores = self.experts[model]
        return scores.get(task, scores.get("general", 0.0))

    def offsets(self, user, task):
        return dict(self.db.execute("SELECT model,value FROM offsets WHERE user=? AND task=?",
                                    (user, task))) if user else {}

    def rank(self, user, task):
        offsets = self.offsets(user, task)
        return sorted(self.experts, key=lambda m: self.prior(task, m) + offsets.get(m, 0), reverse=True)

    def comparison(self, user, task, a, b):
        ident = secrets.token_urlsafe(18)
        with self.db:
            self.db.execute("INSERT INTO comparisons VALUES(?,?,?,?,?,?,NULL)",
                            (ident, user, task, a, b, self.prior(task, a) - self.prior(task, b)))
        return ident

    def feedback(self, ident, user, choice):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT task,a,b,baseline_gap,winner FROM comparisons WHERE id=? AND user=?",
                                  (ident, user)).fetchone()
            if row is None:
                raise KeyError("Unknown comparison")
            task, a, b, gap, winner = row
            if winner:
                if choice != winner:
                    raise ValueError("Comparison already rated")
                return False
            if choice not in ("a", "b"):
                raise ValueError("Choose a or b")
            offsets = self.offsets(user, task)
            log_odds = gap + offsets.get(a, 0) - offsets.get(b, 0)
            p_a = 1 / (1 + math.exp(-max(-40, min(40, log_odds))))
            step = 0.4 * (int(choice == "a") - p_a)
            for model, delta in [(a, step), (b, -step)]:
                value = 0.98 * offsets.get(model, 0) + delta
                self.db.execute("INSERT INTO offsets VALUES(?,?,?,?) ON CONFLICT(user,task,model) "
                                "DO UPDATE SET value=excluded.value", (user, task, model, value))
            self.db.execute("UPDATE comparisons SET winner=? WHERE id=?", (choice, ident))
            return True
