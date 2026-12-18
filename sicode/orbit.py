"""Workspace goals and preferences shared by the terminal and browser."""
from contextlib import closing, contextmanager
from datetime import date
import hashlib
import os
from pathlib import Path
import sqlite3
import stat


HELP = ("/orbit shows this workspace's goals and preferences.\n"
        "/orbit on   ·   /orbit off   ·   Orbit uses the local model only.\n"
        "/orbit goal <goal>   ·   /orbit remember <preference>\n"
        "/orbit watch <goal ID> <relative file> (or off)   ·   /orbit reviewed <goal ID>\n"
        "/orbit remind <goal ID> YYYY-MM-DD (or off)\n"
        "/orbit run <goal ID>   ·   /orbit done <goal ID>   ·   /orbit forget <ID>\n"
        "/orbit disk [drive or folder]   ·   read-only disk & memory optimization scan")

TEXT_ONLY = "Orbit uses the local text model. Remove media or send a text description."
GOAL_PREFIX = "Work on this saved goal: "


def default_disk_target():
    return "C:\\" if os.name == "nt" else "/"


def disk_task_title(path="", workspace_root=None):
    from . import diskscan
    target = diskscan.resolve_scan_target(path, workspace_root=workspace_root)
    return f"Orbit: Scan {target} disk space & memory optimization"


def disk_goal_text(path=""):
    target = (path or "").strip() or default_disk_target()
    return (
        f"Scan {target} using scan_disk (and drill into the largest folders) to report disk usage, "
        "RAM/VRAM/virtual-memory files, and prioritized read-only cleanup & memory optimization tasks."
    )


def disk_optimization_prompt(path="", workspace_root=None):
    from . import diskscan
    target = diskscan.resolve_scan_target(path, workspace_root=workspace_root)
    return (
        f"Scan {target} using the scan_disk tool (and call scan_disk on the largest subdirectories as needed "
        "to inspect what is inside them) to figure out where disk space is going and check physical RAM, GPU VRAM, "
        "and virtual-memory / hibernation files (hiberfil.sys, pagefile.sys, swapfile.sys).\n"
        "Strictly read-only: NEVER delete, move, or modify any files, and do NOT run shell commands.\n"
        "Produce a concise, actionable report with:\n"
        "1. Drive & Memory Overview: total/used/free space on the volume, physical RAM & GPU VRAM usage, and "
        "root virtual-memory / hibernation file sizes.\n"
        "2. Largest Space Consumers: Markdown table of the top directories, cache/temp/trace hotspots, and "
        "single oversized files with exact sizes.\n"
        "3. Prioritized Disk & Memory Optimization Tasks: numbered checklist ranked by reclaimable GiB and safety "
        "(Safe caches/temp/traces, Virtual memory & hibernation tuning, Large model/build/project archives to review), "
        "listing exact paths, estimated GiB saved, and safe read-only instructions the user can run if they choose."
    )


def capture_request(text):
    """Explicit standalone requests to save workspace context bypass model routing."""
    for prefix, action in (("remember for this project:", "remember"), ("project goal:", "goal")):
        if text.lower().startswith(prefix):
            return action + " " + text[len(prefix):].strip()
    return None


class ProjectMemory:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.project = os.path.normcase(str(self.root))
        self.database = Path.home() / ".sicode" / "project-memory.sqlite3"

    @contextmanager
    def connect(self):
        self.database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            with closing(sqlite3.connect(self.database, timeout=5)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("""CREATE TABLE IF NOT EXISTS entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT NOT NULL, kind TEXT NOT NULL,
                    text TEXT NOT NULL, file TEXT, digest TEXT)""")
                db.execute("""CREATE TABLE IF NOT EXISTS reminders (
                    entry_id INTEGER PRIMARY KEY REFERENCES entries(id) ON DELETE CASCADE, day TEXT NOT NULL)""")
                yield db
        except sqlite3.Error as exc:
            raise OSError(f"Could not access SiCode project memory: {exc}") from exc

    def file_state(self, rel):
        path = self.root / rel
        if Path(rel).is_absolute() or not path.resolve().is_relative_to(self.root):
            raise ValueError("Choose a file inside this workspace.")
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Choose a regular file.")
            if info.st_size > 8 * 1024 * 1024:
                return f"stat:{info.st_size}:{info.st_mtime_ns}"
            with path.open("rb") as f:
                digest = hashlib.sha256()
                for chunk in iter(lambda: f.read(65536), b""):
                    digest.update(chunk)
                return digest.hexdigest()
        except FileNotFoundError:
            return "missing"

    def entries(self, *, check_files=False):
        if not self.database.exists():
            return []
        with self.connect() as db:
            rows = [dict(row) for row in db.execute(
                "SELECT id,kind,text,file,digest,day FROM entries LEFT JOIN reminders ON entry_id=id "
                "WHERE project=? ORDER BY id", (self.project,))]
        for row in rows:
            row["changed"] = False
            row["due"] = bool(row["day"] and row["day"] <= date.today().isoformat())
            if check_files and row["file"]:
                try:
                    row["changed"] = self.file_state(row["file"]) != row["digest"]
                except (ValueError, OSError) as exc:
                    row["watch_error"] = str(exc)
            del row["digest"]
        return rows

    def describe(self):
        lines = []
        for row in self.entries(check_files=True):
            line = f"#{row['id']} {row['kind']}: {row['text']}"
            if row["day"]:
                line += f" — {'review due' if row['due'] else 'review on'} {row['day']}"
            if row["file"]:
                line += f" (watching {row['file']})"
            if row["changed"]:
                line += " — file changed; review this goal."
            if row.get("watch_error"):
                line += " — " + row["watch_error"]
            lines.append(line)
        return "\n".join(lines)

    def goal(self, number):
        for row in self.entries():
            if row["kind"] == "goal" and str(row["id"]) == str(number):
                prompt = GOAL_PREFIX + row["text"]
                if row["file"]:
                    prompt += f"\nReview the workspace file {row['file']} in relation to this goal."
                return prompt
        raise ValueError("No matching goal in this workspace.")

    def with_context(self, text):
        rows = self.entries()
        if not rows:
            return text
        # Only explicit, user-saved entries enter the prompt. The current request takes priority.
        context = "\n".join(f"- {r['kind']} #{r['id']}: {r['text']}" for r in rows)
        return f"Saved context for this workspace:\n{context}\n\nCurrent request:\n{text}"

    def command(self, command):
        action, _, arg = command.strip().partition(" ")
        arg = arg.strip()
        if not action:
            return self.describe() or "No saved goals or preferences.\n" + HELP
        if action == "help":
            return HELP
        if action not in ("goal", "remember", "done", "forget", "watch", "reviewed", "remind"):
            raise ValueError(HELP)
        with self.connect() as db:
            if action in ("goal", "remember"):
                if not 0 < len(arg) <= 500:
                    raise ValueError("Enter between 1 and 500 characters.")
                kind = "goal" if action == "goal" else "preference"
                db.execute("BEGIN IMMEDIATE")
                count = db.execute("SELECT count(*) FROM entries WHERE project=?", (self.project,)).fetchone()[0]
                if count >= 32:
                    raise ValueError("This workspace has 32 entries. Finish a goal or forget an entry first.")
                item = db.execute("INSERT INTO entries(project,kind,text) VALUES(?,?,?)",
                                  (self.project, kind, arg))
                return f"Saved {kind} #{item.lastrowid}."
            number, _, rel = arg.partition(" ")
            if not number.isascii() or not number.isdigit() or len(number) > 18 or (rel and action not in ("watch", "remind")):
                raise ValueError(HELP)
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM entries WHERE project=? AND id=?", (self.project, number)).fetchone()
            if row is None or (action != "forget" and row["kind"] != "goal"):
                raise ValueError("No matching entry in this workspace.")
            if action in ("forget", "done"):
                db.execute("DELETE FROM entries WHERE id=?", (row["id"],))
                return f"Completed goal #{number}." if action == "done" else f"Forgot entry #{number}."
            if action == "remind":
                if rel.strip() == "off":
                    db.execute("DELETE FROM reminders WHERE entry_id=?", (row["id"],))
                    return f"Cleared reminder for goal #{number}."
                try:
                    day = date.fromisoformat(rel.strip()).isoformat()
                except ValueError:
                    raise ValueError("Enter a date as YYYY-MM-DD, or off to clear the reminder.") from None
                db.execute("INSERT OR REPLACE INTO reminders(entry_id,day) VALUES(?,?)", (row["id"], day))
                return f"Review goal #{number} on {day}."
            rel = rel.strip() if action == "watch" else row["file"]
            if action == "watch" and rel == "off":
                db.execute("UPDATE entries SET file=NULL, digest=NULL WHERE id=?", (row["id"],))
                return f"Cleared watched file for goal #{number}."
            if not rel:
                raise ValueError("Choose a workspace file with /orbit watch <goal ID> <relative file>.")
            digest = self.file_state(rel)
            if action == "watch" and digest == "missing":
                raise ValueError("Choose an existing workspace file.")
            db.execute("UPDATE entries SET file=?, digest=? WHERE id=?", (rel, digest, row["id"]))
            return f"Watching {rel} for goal #{number}." if action == "watch" else f"Recorded review for goal #{number}."
