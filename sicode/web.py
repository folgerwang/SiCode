"""SiCode in the browser: tasks, a working folder, live progress, approvals, changed files.

`sicode --web` serves a single page on 127.0.0.1 and runs the same two layers as the terminal: requests go to the
local model, or to Claude as architect when the task is set to "Claude plans". The page talks to this server over
JSON and one server-sent event stream; every request needs the token from the URL the server prints.
"""
import base64
import difflib
import json
import mimetypes
import os
import queue
import re
import secrets
import socket
import string
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__, planners, sysinfo
from . import orbit
from .router_ml import PROVIDER_COST, RuntimeRouterML
from .cli import (ARCHITECT_PROMPT, ARCHITECT_TOOLS, DELEGATE, SOLO_API_PROMPT, COMPACT_REQUEST, FALLBACK_MODELS, INIT_REQUEST, INSTRUCTION_FILES,
                  MODEL_ALIASES, MODES, max_ram_cap_gb, ram_cap, vram_cap, have_credentials, load_config, load_saved_key, save_config, short, valid_input)
from .tools import MEDIA_EXTS, SKIP_DIRS, TOOLS, Workspace, clip, read_clipboard_media
from .worker import DIRECT_PROMPT, WORKER_PROMPT, Engine, local_models, parse_reply, run_task

TASKS_DIR = os.path.join(os.path.expanduser("~"), ".sicode", "tasks")
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui", "index.html")


class Splitter:
    """Splits a streamed local reply into reasoning and answer text, dropping the tool-call markup."""

    def __init__(self, on_think, on_answer):
        self.on_think, self.on_answer = on_think, on_answer
        self.buf, self.all, self.state, self.wrote = "", "", "think", False

    def _answer(self, text):
        if not self.wrote:
            text = text.lstrip("\n")
        if text:
            self.on_answer(text)
            self.wrote = True

    def feed(self, delta):
        self.buf += delta
        self.all += delta
        if self.state == "think":
            i = self.buf.find("</think>")
            if i < 0:
                keep = min(len(self.buf), 8)  # may be the start of </think>
                if len(self.buf) > keep:
                    self.on_think(self.buf[:len(self.buf) - keep])
                self.buf = self.buf[len(self.buf) - keep:]
                return
            if self.buf[:i]:
                self.on_think(self.buf[:i])
            self.buf, self.state = self.buf[i + 8:], "answer"
        if self.state == "answer":
            i = self.buf.find("<tool_call>")
            if i >= 0:
                self._answer(self.buf[:i].rstrip())
                self.buf, self.state = "", "call"
                return
            hold = max((k for k in range(1, 11) if self.buf.endswith("<tool_call>"[:k])), default=0)
            ready = self.buf[:len(self.buf) - hold].rstrip()  # trailing whitespace waits: it is dropped at the end
            self._answer(ready)
            self.buf = self.buf[len(ready):]

    def finish(self):
        """Returns True when the reply had no </think>: what was shown as reasoning was the answer."""
        if self.state == "answer":
            self._answer(self.buf.rstrip())
        elif self.state == "think" and self.buf:
            self.on_think(self.buf)
        return self.state == "think" and bool(self.all.strip())


def diff_lines(old, new, limit=400):
    if old is None:
        lines = ["+" + x for x in new.split("\n")]
        added, removed = len(lines), 0
    else:
        lines = list(difflib.unified_diff(old.replace("\r\n", "\n").split("\n"), new.replace("\r\n", "\n").split("\n"),
                                          lineterm="", n=3))[2:]
        added = sum(1 for x in lines if x.startswith("+"))
        removed = sum(1 for x in lines if x.startswith("-"))
    more = max(0, len(lines) - limit)
    return [x[:400] for x in lines[:limit]], added, removed, more


class Task:
    def __init__(self, workspace, tid=None):
        self.id = tid or uuid.uuid4().hex[:12]
        self.title = "New task"
        self.orbit_mode = False
        self.workspace = workspace
        self.created = time.time()
        self.elapsed = 0.0
        self.started = None
        self.items = []
        self.rev = 0
        self.summary = ""      # replaces the transcript as the seed of the next local conversation (compact)
        self.messages = []     # Claude's conversation for this task (kept in memory only)
        self.sessions = {}     # planner -> the session id of its command-line tool, to continue with
        self.session_upto = {} # session_key -> len(self.items) at end of that provider's last turn
        self.undo = []         # (label, {path: content before}) per request that changed files
        self.changed = {}      # path -> content before the task first changed it (None: new file)
        self.model_usage = {}  # model_label -> {"runs": int, "tokens": int, "cost": float, "cloud": bool}

    def record_model(self, label, tokens=0, cost=0.0, cloud=True):
        m = self.model_usage.setdefault(label, {"runs": 0, "tokens": 0, "cost": 0.0, "cloud": bool(cloud)})
        m["runs"] += 1
        m["tokens"] += int(tokens or 0)
        m["cost"] += float(cost or 0.0)

    def head(self):
        return {"id": self.id, "title": self.title, "workspace": self.workspace, "created": self.created,
                "elapsed": self.elapsed, "started": self.started, "orbit_mode": self.orbit_mode}

    def save(self):
        os.makedirs(TASKS_DIR, exist_ok=True)
        with open(os.path.join(TASKS_DIR, self.id + ".json"), "w", encoding="utf-8") as f:
            json.dump({**self.head(), "started": None, "items": self.items, "summary": self.summary,
                       "sessions": self.sessions, "session_upto": self.session_upto,
                       "model_usage": self.model_usage}, f)

    @staticmethod
    def load(path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        t = Task(d["workspace"], d["id"])
        t.title, t.created, t.items, t.summary = d["title"], d["created"], d["items"], d.get("summary", "")
        # Older goal runs stored only the generated request in the transcript.
        saved_mode = d.get("orbit_mode", d.get("beacon_mode", d.get("muse_mode")))
        t.orbit_mode = bool(saved_mode) if saved_mode is not None else any(
            it.get("type") == "user" and it.get("text", "").startswith(orbit.GOAL_PREFIX)
            for it in t.items)
        t.elapsed = float(d.get("elapsed") or 0.0)
        t.sessions = d.get("sessions") or {}
        t.session_upto = d.get("session_upto") or {}
        t.model_usage = d.get("model_usage") or {}
        for it in t.items:  # nothing is still running or waiting after a restart
            if it.get("status") in ("pending", "running"):
                it["status"] = "stopped"
        return t

    def transcript(self, limit=24000, start=0, end=None):
        """What was said so far, to seed a new or switched model conversation with."""
        parts = []
        for it in self.items[start:end]:
            if it["type"] == "user":
                parts.append("User: " + it["text"])
            elif it["type"] == "assistant" and it.get("text"):
                who = it.get("who") or "assistant"
                parts.append(f"Assistant ({who}): " + it["text"])
            elif it["type"] == "diff" and it.get("status") == "applied":
                parts.append(f"[changed {it['path']}]")
            elif it["type"] == "command" and it.get("status") == "done":
                parts.append(f"[ran: {it['command'][:200]}]")
        text = "\n\n".join(parts)
        return text[-limit:]

    def compact_transcript(self, start=0, end=None, limit=4500):
        """Compacted context summary for hand-off when switching cloud providers."""
        slice_items = self.items[start:end]
        if not slice_items:
            return ""
        changed, cmds, turns = [], [], []
        total = len(slice_items)
        for i, it in enumerate(slice_items):
            tp = it.get("type")
            recent = i >= total - 4
            if tp == "user":
                turns.append("User: " + clip(str(it.get("text") or "").strip(), 400 if recent else 220))
            elif tp == "assistant" and it.get("text"):
                who = it.get("who") or "assistant"
                txt = str(it["text"]).strip()
                cap = 600 if recent else 260
                if len(txt) > cap:
                    txt = txt[:cap // 2].rstrip() + " ... " + txt[-(cap // 2):].lstrip()
                turns.append(f"Assistant ({who}): {txt}")
            elif tp == "diff" and it.get("status") == "applied" and it.get("path"):
                if it["path"] not in changed:
                    changed.append(it["path"])
            elif tp == "command" and it.get("status") == "done" and it.get("command"):
                cmds.append(str(it["command"]).strip().splitlines()[0][:120])
        out = []
        if changed:
            out.append("Files changed: " + ", ".join(changed[-20:]))
        if cmds:
            out.append("Commands run: " + "; ".join(cmds[-8:]))
        if turns:
            out.append("\n".join(turns))
        return "\n".join(out)[-limit:]


STAGE_EXTS = {
    ".svg": "image/svg+xml",
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".obj": "model/obj",
    ".stl": "model/stl",
}


def _scan_media_files(root, max_files=5000):
    """Snapshot workspace media & stage files as rel_path -> (mtime_ns, size, mime)."""
    out = {}
    if not root or not os.path.isdir(root):
        return out
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and d != ".sicode"]
        for fn in filenames:
            seen += 1
            if seen > max_files:
                return out
            ext = os.path.splitext(fn)[1].lower()
            mime = MEDIA_EXTS.get(ext) or STAGE_EXTS.get(ext)
            if not mime:
                continue
            full = os.path.join(dirpath, fn)
            try:
                st = os.stat(full)
            except OSError:
                continue
            rel = os.path.relpath(full, root).replace("\\", "/")
            out[rel] = (st.st_mtime_ns, st.st_size, mime)
    return out


class Web:
    def __init__(self, a):
        self.a = a
        self.mode = a.mode
        self.allowed = set()
        self.lock = threading.RLock()
        self.engine_lock = threading.Lock()
        self._ctx = threading.local()
        self.active = {}          # task_id -> run context dict (supports concurrent projects)
        self.sim_procs = {}       # task_id -> {"proc": Popen, "cmd": str, "url": str, "logs": str}
        # previewed workspace pages get their own token: it opens /preview/ only, never the API
        self.preview_token = secrets.token_urlsafe(16)
        self.subs = []            # event queues of the connected pages
        self.tasks = {}
        self.engine = None
        self.engine_task = None   # the task whose conversation the engine holds
        self.local_open = False
        self.run_id = 0           # incremented on each run and on force-stop so stale threads cannot clobber state
        self.waiting = {}         # approval item id -> [threading.Event, answer]
        self.client = self.anthropic = None
        self.usage = {"in": 0, "out": 0, "cache_read": 0, "local": 0, "cloud_est": 0, "cost_usd": 0.0, "tok_per_min": 0.0, "local_tok_s": 0.0}
        self._usage_t0 = time.time()
        self.ml = RuntimeRouterML()
        self._fallback_ctx = {"task": None, "ws": None, "stop": False, "cmd_item": None,
                              "tool_item": None, "sub": False, "by": "", "planner_chat": None, "monitor_chat": None}
        cfg = load_config()
        if cfg.get("backend") in ("vulkan", "cuda", "cpu"):
            self.a.backend = cfg["backend"]
        self.enabled_planners = dict(cfg.get("enabled_planners") or {})
        for k in planners.PLANNERS:
            if k not in self.enabled_planners:
                self.enabled_planners[k] = (k == "api" and have_credentials()) or bool(planners.find(k))
        self.planner_usage = {}
        raw_usage = cfg.get("planner_usage") or {}
        for k in planners.PLANNERS:
            u = raw_usage.get(k) or {}
            self.planner_usage[k] = {
                "used": int(u.get("used", 0)),
                "quota_left": float(u.get("quota_left", 100.0)),
                "quota_manual": bool(u.get("quota_manual", False)),
            }
        self.mix_auto = bool(cfg.get("mix_auto", True))
        self.project_cloud_ratio = {os.path.realpath(k): max(0, min(100, int(v)))
                                    for k, v in (cfg.get("project_cloud_ratio") or {}).items()}
        self.planner = a.planner if a.planner != "auto" else cfg.get("planner") or \
            planners.pick_primary_planner(self.enabled_planners, self.planner_usage, have_credentials())
        self.planner_models = dict(cfg.get("planner_models") or {})
        if cfg.get("agy_model") and "agy" not in self.planner_models:
            self.planner_models["agy"] = cfg["agy_model"]
        self.planner_efforts = dict(cfg.get("planner_efforts") or {})
        self.watchdog_minutes = float(cfg.get("watchdog_minutes", 10))
        self.load_tasks()

    def _run(self):
        return getattr(self._ctx, "run", self._fallback_ctx)

    @property
    def busy(self):
        with self.lock:
            return next(iter(self.active), None)

    def _make_prop(key):
        return property(lambda self: self._run()[key], lambda self, v: self._run().__setitem__(key, v))

    task = _make_prop("task")
    ws = _make_prop("ws")
    stop = _make_prop("stop")
    cmd_item = _make_prop("cmd_item")
    tool_item = _make_prop("tool_item")
    sub = _make_prop("sub")
    by = _make_prop("by")
    planner_chat = _make_prop("planner_chat")
    monitor_chat = _make_prop("monitor_chat")
    del _make_prop

    def load_tasks(self):
        if not os.path.isdir(TASKS_DIR):
            return
        for name in os.listdir(TASKS_DIR):
            if name.endswith(".json"):
                try:
                    t = Task.load(os.path.join(TASKS_DIR, name))
                    self.tasks[t.id] = t
                except (OSError, ValueError, KeyError):
                    continue

    # --- events to the page ---

    def send(self, event):
        data = json.dumps(event)
        with self.lock:
            for q in self.subs:
                q.put(data)

    def unload_engine(self):
        with self.lock:
            if self.engine is not None:
                try:
                    self.engine.close()
                except Exception:
                    pass
                self.engine = None
                self.engine_task = None
                self.local_open = False

    def _effective_usage(self):
        detected = planners.detect_account_usage()
        eff = {}
        for k in planners.PLANNERS:
            u = dict(self.planner_usage.get(k) or {"used": 0, "quota_left": 100.0, "quota_manual": False})
            d = detected.get(k) or {}
            u["used_5h"] = int(d.get("used_5h", 0))
            u["used_24h"] = int(d.get("used_24h", 0))
            if not u.get("quota_manual"):
                u["quota_left"] = float(d.get("est_quota_left", 100.0))
            eff[k] = u
        return eff

    def state(self):
        e = self.engine
        avail = set(planners.available_planners(have_credentials()))
        eff_usage = self._effective_usage()
        avail_enabled = [k for k in avail if self.enabled_planners.get(k, False)]
        cands = avail_enabled or [self.planner]
        primary, primary_effort, _ = self.ml.recommend(
            "", cands, cloud_ratio=10, usage_map=eff_usage, default_efforts=self.planner_efforts,
        )
        elapsed_min = max(1.0 / 60.0, (time.time() - self._usage_t0) / 60.0)
        total_tok = self.usage["local"] + self.usage["in"] + self.usage["out"] + self.usage.get("cloud_est", 0)
        self.usage["tok_per_min"] = round(total_tok / elapsed_min, 1)
        with self.lock:
            busy_tasks = list(self.active.keys())
        project_models = {}
        for t in self.tasks.values():
            ws_key = os.path.realpath(t.workspace)
            pm = project_models.setdefault(ws_key, {})
            if t.model_usage:
                for k, v in t.model_usage.items():
                    cur = pm.setdefault(k, {"runs": 0, "tokens": 0, "cost": 0.0, "cloud": bool(v.get("cloud", True))})
                    cur["runs"] += int(v.get("runs", 0))
                    cur["tokens"] += int(v.get("tokens", 0))
                    cur["cost"] += float(v.get("cost", 0.0))
            else:
                for it in t.items:
                    if it.get("type") == "assistant" and it.get("who"):
                        who = it["who"]
                        cur = pm.setdefault(who, {"runs": 0, "tokens": 0, "cost": 0.0, "cloud": who != "local"})
                        cur["runs"] += 1
        project_models_out = {
            ws: sorted(
                [{"model": k, "runs": v["runs"], "tokens": v["tokens"], "cost": round(v["cost"], 4), "cloud": v["cloud"]}
                 for k, v in m.items()],
                key=lambda x: (-x["runs"], -x["tokens"]),
            )
            for ws, m in project_models.items()
        }
        return {"version": __version__, "mode": self.mode, "modes": MODES, "model": self.a.model, "effort": self.a.effort,
                "busy": busy_tasks[0] if busy_tasks else None, "busy_tasks": busy_tasks,
                "key": have_credentials(), "planner": self.planner, "vram_cap": vram_cap(self.a),
                "ram_cap": ram_cap(self.a), "ram_max_cap": max_ram_cap_gb(),
                "watchdog_minutes": self.watchdog_minutes,
                "mix_auto": self.mix_auto, "primary_planner": primary, "primary_effort": primary_effort,
                "project_cloud_ratio": self.project_cloud_ratio,
                "project_models": project_models_out,
                "enabled_planners": self.enabled_planners, "planner_usage": eff_usage,
                "ml_summary": self.ml.summary()[:6],
                "local_model": self.a.worker_model, "local_models": local_models((self.a.worker_model,)),
                "planner_models": self.planner_models, "planner_efforts": self.planner_efforts,
                "agy_models": planners.agy_base_models(), "tclaude_models": planners.tclaude_models(),
                "planners": [{"id": k, "label": v, "found": k == "api" or (k in avail),
                              "installed": k in avail, "enabled": bool(self.enabled_planners.get(k, False)),
                              "usage": eff_usage.get(k, {"used": 0, "used_5h": 0, "used_24h": 0, "quota_left": 100.0})}
                             for k, v in planners.PLANNERS.items()], "default_workspace": os.path.realpath(self.a.dir),
                "engine": bool(e), "ctx": e.ctx if e else 0, "backend": self.a.backend,
                "preview_token": self.preview_token,
                "ctx_used": e.ctx_used if e and self.local_open else 0, "ctx_task": self.engine_task,
                "usage": self.usage,
                "tasks": [t.head() for t in sorted(self.tasks.values(), key=lambda t: -t.created)]}

    def sys(self):
        """Memory and expert-cache figures for the bar at the top of the page."""
        e = self.engine
        c = e.cache if e else None
        return {"ram": sysinfo.ram(), "vram": sysinfo.vram(),
                "engine_ram": sysinfo.process_ram(e.proc.pid) if e else None,
                "local_tok_s": self.usage.get("local_tok_s", 0.0),
                "backend": self.a.backend,
                "cache": {"last": c["last"], "all": c["hits"] / (c["hits"] + c["misses"]), "cached": c["cached"],
                          "experts": c["experts"]} if c and c["hits"] + c["misses"] else None}

    def tick(self):
        """Sends the memory figures to the open pages every two seconds."""
        while True:
            time.sleep(2)
            if self.subs:
                try:
                    self.send({"op": "sys", "sys": self.sys()})
                except Exception:  # a figure that cannot be read must not end the updates
                    pass

    def push_state(self):
        self.send({"op": "state", "state": self.state()})

    def add(self, **item):
        t = self.task
        with self.lock:
            item["id"] = len(t.items)
            if item.get("status") == "running" and "ts" not in item:
                item["ts"] = time.time()
            if self.sub:
                item["sub"] = True
            if self.by and item["type"] in ("diff", "command", "tool", "delegate"):
                item["by"] = self.by
            t.items.append(item)
            t.rev += 1
            self.send({"op": "add", "task": t.id, "rev": t.rev, "item": item})
        return item

    def append(self, item, text):
        t = self.task
        with self.lock:
            item["text"] = item.get("text", "") + text
            t.rev += 1
            self.send({"op": "append", "task": t.id, "rev": t.rev, "id": item["id"], "text": text})

    def update(self, item, *, task=None, **fields):
        t = self.task if task is None else task
        with self.lock:
            if fields.get("status") == "running" and "ts" not in item and "ts" not in fields:
                fields["ts"] = time.time()
            elif fields.get("status") in ("done", "error", "stopped", "applied", "declined") and item.get("ts") and "dur" not in item and "dur" not in fields:
                fields["dur"] = round(max(0.0, time.time() - item["ts"]), 1)
            item.update(fields)
            t.rev += 1
            self.send({"op": "update", "task": t.id, "rev": t.rev, "id": item["id"], "fields": fields})

    # --- permissions ---

    def wait_answer(self, item):
        ev = [threading.Event(), "no"]
        self.waiting[item["id"]] = ev
        try:
            while not ev[0].wait(0.3):
                if self.stop:
                    raise KeyboardInterrupt
        finally:
            self.waiting.pop(item["id"], None)
        return ev[1]

    def approve_edit(self, path, old, new):
        lines, added, removed, more = diff_lines(old, new)
        item = self.add(type="diff", path=path, new_file=old is None, added=added, removed=removed, lines=lines,
                        more=more, status="pending" if self.mode == "ask" else "applied")
        if self.mode == "ask":
            answer = self.wait_answer(item)
            if answer == "always":
                self.mode = "edits"
                self.push_state()
            ok = answer in ("yes", "always")
            self.update(item, status="applied" if ok else "declined")
            if not ok:
                return False
        self.task.changed.setdefault(path, old)
        self.send({"op": "changed", "task": self.task.id, "files": sorted(self.task.changed)})
        return True

    def approve_command(self, command):
        words = command.split()
        first = words[0].lower() if words else ""
        ask = not (self.mode == "auto" or first in self.allowed)
        item = self.add(type="command", command=command, first=first, status="pending" if ask else "running")
        if ask:
            answer = self.wait_answer(item)
            if answer == "always":
                self.allowed.add(first)
            if answer not in ("yes", "always"):
                self.update(item, status="declined")
                return False
            self.update(item, status="running")
        self.cmd_item = item
        return True

    def show_plan(self, plan):
        steps = plan if isinstance(plan, list) else planners.parse_plan(plan)
        if steps:
            self.add(type="plan", steps=steps)

    def on_call(self, name, args):
        self.tool_item = None
        if name in ("write_file", "edit_file", "run_command", "update_plan"):
            return  # these show themselves: the diff, the command, the plan
        self.tool_item = self.add(type="tool", name=name, args=short(args), status="running")

    def on_result(self, result):
        if self.cmd_item is not None:
            head, _, body = result.partition("\n")
            self.update(self.cmd_item, status="done" if head.startswith("exit code") else "error",
                        exit=head, output=clip(body, 6000))
            self.cmd_item = None
        elif getattr(self, "tool_item", None) is not None:
            err = result.startswith("error")
            self.update(self.tool_item, status="error" if err else "done",
                        output=result.splitlines()[0][:300] if err else clip(result, 3000))
            self.tool_item = None

    # --- the local model ---

    def start_engine(self):
        if self.engine is None:
            name = next((m["label"] for m in local_models((self.a.worker_model,)) if os.path.normcase(m["path"]) ==
                         os.path.normcase(self.a.worker_model)), os.path.basename(self.a.worker_model))
            note = self.add(type="note", text=f"Loading the local model {name} ...", status="running", progress=0.05)
            # The engine reports progress on a separate thread without the request's task context.
            owner = self.task

            def loading(pct, stage):
                with self.lock:
                    if note.get("status") == "running":
                        self.update(note, task=owner, text=f"Loading {name}: {stage} ...", progress=pct)

            t0 = time.time()
            self.engine = Engine(
                self.a.exe, self.a.worker_model, self.a.backend, vram_cap_gb=vram_cap(self.a),
                ram_cap_gb=ram_cap(self.a), on_progress=loading,
            )
            self.update(note, text=f"{name} ready in {time.time() - t0:.0f} s "
                                   f"(context {self.engine.ctx:,} tokens)", status="done", progress=1.0)
        return self.engine

    def instructions(self):
        for name in INSTRUCTION_FILES:
            p = os.path.join(self.ws.root, name)
            if os.path.isfile(p):
                with open(p, encoding="utf-8", errors="replace") as f:
                    return name, clip(f.read(), 12000)
        return None, ""

    def run_local(self, text, prompt, *, prior=None):
        """One request on the local model, streamed into the task. Returns (answer, stats)."""
        with self.engine_lock:
            engine = self.start_engine()
            if self.stop:
                raise KeyboardInterrupt
            # Determine ownership only after the previous local task has released the engine.
            t = self.task
            fresh = prior is None or not (self.local_open and self.engine_task == t.id)
            if prior is None:  # delegated brief
                self.engine_task, self.local_open = None, False
            else:
                if fresh:
                    seed = t.summary or prior
                    if seed:
                        text = f"Summary of the conversation so far:\n{seed}\n\nThe user's next request:\n{text}"
                else:
                    text = self._with_missing_context(t, "local", text, prior=prior, has_session=True)
                self.engine_task, self.local_open = t.id, True
            cur = {"think": None, "answer": None}

            def think(t):
                if cur["think"] is None:
                    cur["think"] = self.add(type="think", text="", status="running")
                self.append(cur["think"], t)

            def answer(t):
                if cur["think"] is not None and cur["think"].get("status") == "running":
                    self.update(cur["think"], status="done")
                if cur["answer"] is None:
                    cur["answer"] = self.add(type="assistant", who="local", text="")
                self.append(cur["answer"], t)

            split = [Splitter(think, answer)]

            def on_event(kind, data):
                if self.stop:
                    raise KeyboardInterrupt
                if kind == "delta":
                    split[0].feed(data)
                elif kind == "reply":
                    if split[0].finish() and cur["think"] is not None:  # no </think>: it was the answer all along
                        self.update(cur["think"], type="assistant", who="local", status="done")
                    elif cur["think"] is not None:
                        self.update(cur["think"], status="done")
                    cur["think"] = cur["answer"] = None
                    split[0] = Splitter(think, answer)
                elif kind == "call":
                    self.on_call(*data)
                elif kind == "result":
                    self.on_result(data)
                elif kind == "stats":
                    self.usage["local"] += data["gen_tokens"]
                    if data.get("gen_tokens", 0) > 0 and data.get("gen_tps", 0) > 0:
                        self.usage["local_tok_s"] = round(data["gen_tps"], 1)
                    self.push_state()
                    self.send({"op": "sys", "sys": self.sys()})

            def _run_watchdog():
                done_ev = threading.Event()
                if not self.task.orbit_mode and self.watchdog_minutes > 0:
                    run_ctx = self._run()
                    threading.Thread(
                        target=self._local_watchdog,
                        args=(self.task, text, run_ctx.get("run_id"), done_ev, run_ctx),
                        daemon=True,
                    ).start()
                return done_ev

            wd_done = _run_watchdog()
            try:
                return run_task(engine, self.ws, text, on_event, effort=self.a.worker_effort, fresh=fresh, prompt=prompt,
                                instructions=self.instructions()[1], stream=True)
            finally:
                wd_done.set()
                for it in cur.values():
                    if it is not None and it.get("status") == "running":
                        self.update(it, status="done")

    def _cloud_check(self, prompt, should_stop):
        if self.planner == "api":
            if not have_credentials():
                raise RuntimeError("no Claude API key configured")
            if self.anthropic is None:
                self.anthropic = load_anthropic()
            if self.client is None:
                self.client = self.anthropic.Anthropic()
            msg = self.client.messages.create(
                model=self.a.model, max_tokens=256,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in msg.content if b.type == "text")
        if not planners.find(self.planner):
            raise RuntimeError(f"{self.planner} is not installed")
        chat = planners.Planner(
            self.planner, self.task.workspace,
            model=self.planner_models.get(self.planner) or None,
            effort="low", solo=True, allow_shell=False, raw=True,
        )
        self.monitor_chat = chat
        try:
            return chat.ask(prompt, should_stop=should_stop)
        finally:
            if self.monitor_chat is chat:
                self.monitor_chat = None

    @staticmethod
    def _parse_monitor_decision(reply):
        import re
        raw = (reply or "").strip()
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                data = json.loads(m.group(0))
                act = str(data.get("action", "")).strip().lower()
                reason = str(data.get("reason", "")).strip() or "no reason given"
                if act in ("wait", "stop"):
                    return act, reason
            except ValueError:
                pass
        low = raw.lower()
        act = "stop" if re.search(r"\bstop\b", low) and not re.search(r"\bwait\b", low) else "wait"
        return act, (raw.splitlines()[0][:160] if raw else "no details")

    def _local_watchdog(self, task, request_text, rid, done_ev, run_ctx=None):
        self._ctx.run = run_ctx or self.active.get(task.id) or {
            "task": task, "ws": None, "stop": False, "run_id": rid,
            "cmd_item": None, "tool_item": None, "sub": False, "by": "",
            "planner_chat": None, "monitor_chat": None,
        }
        interval = max(10.0, self.watchdog_minutes * 60.0)
        t_start = time.monotonic()
        while not done_ev.wait(interval):
            cur_ctx = self.active.get(task.id)
            if self.stop or not cur_ctx or cur_ctx.get("run_id") != rid:
                return
            if self.waiting:
                continue
            elapsed_m = (time.monotonic() - t_start) / 60.0
            lines = []
            for it in task.items[-15:]:
                tp = it.get("type", "")
                st = it.get("status", "")
                if tp == "command":
                    lines.append(f"- command [{st}]: {str(it.get('command', ''))[:160]} | {str(it.get('exit', ''))} | {str(it.get('output', ''))[:200]}")
                elif tp == "tool":
                    lines.append(f"- tool {it.get('name')} [{st}]: {str(it.get('args', ''))[:120]}")
                elif tp in ("assistant", "think", "note", "error"):
                    lines.append(f"- {tp} [{st}]: {str(it.get('text', ''))[-200:]}")
            prompt = (
                f"You are monitoring a local coding model job that has been running for {elapsed_m:.1f} minutes.\n"
                f"Decide whether it is making genuine progress (wait) or is stuck/hung/looping (stop).\n\n"
                f"Original request:\n{request_text[:800]}\n\n"
                f"Recent activity (newest last):\n" + ("\n".join(lines) or "(no recent items)") + "\n\n"
                f'Reply with JSON ONLY: {{"action": "wait" or "stop", "reason": "brief explanation"}}'
            )
            note = self.add(type="note", text=f"Cloud monitor ({elapsed_m:.0f}m): checking local job ...", status="running")
            try:
                reply = self._cloud_check(prompt, lambda: done_ev.is_set() or self.stop or self.active.get(task.id, {}).get("run_id") != rid)
                action, reason = self._parse_monitor_decision(reply)
            except Exception as e:
                self.update(note, status="done", text=f"Cloud monitor skipped: {str(e)[:160]}")
                continue
            if done_ev.is_set() or self.stop or self.active.get(task.id, {}).get("run_id") != rid:
                self.update(note, status="done")
                return
            if action == "stop":
                restarts = int((cur_ctx or {}).get("restarts", 0))
                done_ev.set()
                if restarts < 3:
                    self.update(note, status="done",
                                text=f"Cloud monitor: lock detected ({reason}) — restarting & continuing ({restarts + 1}/3) ...")
                    self.force_stop(task.id)
                    self._start_work(task, request_text, "local", restarts=restarts + 1)
                else:
                    self.update(note, status="done", text=f"Cloud monitor: STOP — {reason} (max auto-restarts reached)")
                    self.force_stop(task.id)
                return
            self.update(note, status="done", text=f"Cloud monitor: WAIT — {reason}")

    def _with_missing_context(self, task, session_key, prompt_text, prior="", has_session=True):
        """Pass compacted prior context (when switching to a new provider) or compacted delta turns."""
        cur_end = max(0, len(task.items) - 1)  # exclude the just-added user message
        if not has_session or session_key not in task.session_upto:
            seed = task.summary or task.compact_transcript(end=cur_end) or prior
            if seed:
                return f"Compacted context from earlier turns in this task:\n{seed}\n\nCurrent request:\n{prompt_text}"
            return prompt_text
        prev_idx = int(task.session_upto[session_key])
        if prev_idx < cur_end:
            delta = task.compact_transcript(start=prev_idx, end=cur_end)
            if delta:
                return f"Compacted updates from other models since your last turn:\n{delta}\n\nCurrent request:\n{prompt_text}"
        return prompt_text

    def local_turn(self, text, prior):
        t = self.task
        t0 = time.time()
        _, stats = self.run_local(text, DIRECT_PROMPT, prior=prior)
        t.session_upto["local"] = len(t.items)
        speed = stats["gen_tokens"] / max(stats["gen_s"], 1e-9)
        self.add(type="stats", text=f"Local model: {stats['steps']} steps, {stats['gen_tokens']:,} tokens at "
                                    f"{speed:.0f} tok/s, {time.time() - t0:.0f} s")

    def compact(self):
        t = self.task
        with self.engine_lock:
            if not (self.local_open and self.engine_task == t.id and self.engine is not None):
                self.add(type="note", text="Nothing to compact: this task has no open local conversation.")
                return
            note = self.add(type="note", text="Summarising the conversation ...", status="running")
            reply = self.engine.turn(COMPACT_REQUEST)
        t.summary = parse_reply(reply["text"])[1]
        self.local_open = False
        self.update(note, status="done", text=f"Compacted: {reply['ctx_used']:,} tokens of context replaced by a "
                                              f"summary of {len(t.summary.split()):,} words.")

    # --- Claude as architect ---

    def delegate(self, brief):
        self.ws.changed.clear()
        by, self.by = self.by, "l" if self.by else ""
        item = self.add(type="delegate", text=brief, status="running")
        self.sub = True
        t0 = time.time()
        try:
            report, stats = self.run_local(brief, WORKER_PROMPT)
        finally:
            self.sub = False
            self.by = by
        self.update(item, status="done", stats=f"{stats['steps']} steps, {stats['gen_tokens']:,} tokens, "
                                               f"{time.time() - t0:.0f} s")
        changed = sorted(self.ws.changed)
        return "WORKER REPORT\n" + report + "\n\nFILES CHANGED\n" + ("\n".join(changed) if changed else "none")

    def run_tool(self, block):
        tool = next((x for x in [DELEGATE] + TOOLS if x["name"] == block.name), None)
        if tool is None or not valid_input(tool, block.input):
            return {"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                    "content": "INVALID_JSON: the tool input did not match the schema; send the call again."}
        if block.name == "delegate":
            result = self.delegate(block.input["task"])
        else:
            self.on_call(block.name, block.input)
            result = self.ws.call(block.name, block.input)
            self.on_result(result)
        return {"type": "tool_result", "tool_use_id": block.id, "content": result}

    def claude_turn(self, text, solo=False, media_items=None, prior=""):
        t = self.task
        key = "api" + (":solo" if solo else "")
        text = self._with_missing_context(t, key, text, prior=prior, has_session=bool(t.messages))
        if self.client is None:
            if not have_credentials():
                self.add(type="error", text="No Claude API key is set. Add one in Settings, or switch this request "
                                            "to the local model.")
                return
            import anthropic
            self.anthropic, self.client = anthropic, anthropic.Anthropic()
        an = self.anthropic
        mark = len(t.messages)
        imgs = [m for m in (media_items or []) if str(m.get("mime", "")).startswith("image/")]
        if imgs:
            blocks = []
            for m in imgs:
                try:
                    with open(m["path"], "rb") as f:
                        b64 = base64.b64encode(f.read()).decode("ascii")
                    blocks.append({"type": "image", "source": {"type": "base64", "media_type": m["mime"], "data": b64}})
                except OSError:
                    continue
            blocks.append({"type": "text", "text": text})
            t.messages.append({"role": "user", "content": blocks})
        else:
            t.messages.append({"role": "user", "content": text})
        name, notes = self.instructions()
        system = (SOLO_API_PROMPT if solo else ARCHITECT_PROMPT) + \
            (f"\n\n# Project instructions ({name})\n\n{notes}" if notes else "")
        tools = [{**x, "eager_input_streaming": True} for x in (TOOLS if solo else ARCHITECT_TOOLS)]
        extra = {}
        if self.a.model in FALLBACK_MODELS:
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            while True:
                item = None
                with self.client.beta.messages.stream(
                    model=self.a.model, max_tokens=32000, system=system, tools=tools, messages=t.messages,
                    thinking={"type": "adaptive"}, output_config={"effort": self.a.effort},
                    cache_control={"type": "ephemeral"}, **extra,
                ) as stream:
                    for piece in stream.text_stream:
                        if self.stop:
                            raise KeyboardInterrupt
                        if item is None:
                            item = self.add(type="assistant", who="claude", text="")
                        self.append(item, piece)
                    msg = stream.get_final_message()
                u = msg.usage
                self.usage["in"] += u.input_tokens + (u.cache_creation_input_tokens or 0)
                self.usage["cache_read"] += u.cache_read_input_tokens or 0
                self.usage["out"] += u.output_tokens
                self.push_state()
                t.messages.append({"role": "assistant", "content": msg.content})
                if msg.stop_reason == "pause_turn":
                    continue
                if msg.stop_reason == "refusal":
                    self.add(type="error", text="Claude declined this request.")
                    return
                if msg.stop_reason == "max_tokens":
                    self.add(type="error", text="Claude's reply hit the length limit.")
                    return
                calls = [b for b in msg.content if b.type == "tool_use"]
                if msg.stop_reason != "tool_use" or not calls:
                    t.session_upto[key] = len(t.items)
                    return
                t.messages.append({"role": "user", "content": [self.run_tool(b) for b in calls]})
        except KeyboardInterrupt:
            del t.messages[mark:]
            raise
        except an.AuthenticationError:
            del t.messages[mark:]
            self.add(type="error", text="The Claude API rejected the key. Set a valid one in Settings.")
        except an.RateLimitError:
            del t.messages[mark:]
            self.add(type="error", text="Rate limited by the Claude API; try again in a minute.")
        except an.APIStatusError as e:
            del t.messages[mark:]
            self.add(type="error", text=f"Claude API error {e.status_code}: {e.message}")
        except an.APIConnectionError:
            del t.messages[mark:]
            self.add(type="error", text="Could not reach the Claude API (network).")

    def _record_planner_usage(self, planner_id):
        u = self.planner_usage.setdefault(planner_id, {"used": 0, "quota_left": 100.0})
        u["used"] = int(u.get("used", 0)) + 1
        try:
            save_config(planner_usage=self.planner_usage)
        except OSError:
            pass
        self.push_state()

    def _active_planner(self, route, text="", media=None, cloud_ratio=10):
        avail = [k for k in planners.available_planners(have_credentials()) if self.enabled_planners.get(k, False)]
        if route in ("hybrid", "cloud") and self.mix_auto:
            cands = avail or [self.planner]
            best_p, best_ef, _ = self.ml.recommend(
                text, cands, media=media, cloud_ratio=cloud_ratio,
                usage_map=self._effective_usage(), default_efforts=self.planner_efforts,
            )
            return best_p, best_ef
        ef = self.planner_efforts.get(self.planner) or ("high" if self.planner == "api" else "medium")
        return self.planner, ef

    def _providers_summary(self, primary):
        avail = set(planners.available_planners(have_credentials()))
        eff_usage = self._effective_usage()
        lines = []
        for k, label in planners.PLANNERS.items():
            if k == primary or k not in avail or not self.enabled_planners.get(k, False):
                continue
            m = self.planner_models.get(k) or (self.a.model if k == "api" else "default")
            ef = self.planner_efforts.get(k) or (self.a.effort if k == "api" else "default")
            q = eff_usage.get(k, {}).get("quota_left", 100.0)
            lines.append(f'- "{k}" ({label}): model={m}, effort={ef}, usage_left={q:.0f}%')
        return "\n".join(lines)

    def delegate_cloud(self, task_text, meta):
        prov = (meta.get("provider") or "").strip().lower()
        avail = set(planners.available_planners(have_credentials()))
        if prov not in avail or not self.enabled_planners.get(prov, False):
            return self.delegate(task_text)
        model = meta.get("model") or self.planner_models.get(prov) or None
        effort = meta.get("effort") or self.planner_efforts.get(prov) or None
        item = self.add(type="delegate", task=f"[{prov}" + (f":{effort}" if effort else "") + f"] {task_text}", status="running")
        self.sub = True
        snap = self.ws.snapshot()
        try:
            if prov == "api":
                if self.anthropic is None:
                    self.anthropic = load_anthropic()
                if self.client is None:
                    self.client = self.anthropic.Anthropic()
                msg = self.client.messages.create(
                    model=model or self.a.model, max_tokens=2048,
                    messages=[{"role": "user", "content": task_text}],
                )
                reply = "".join(b.text for b in msg.content if b.type == "text")
            else:
                chat = planners.Planner(
                    prov, self.task.workspace, model=model, effort=effort,
                    solo=True, allow_shell=self.mode == "auto",
                )
                self.planner_chat = chat
                try:
                    reply = chat.ask(task_text, lambda: self.stop)
                finally:
                    self.planner_chat = None
            self._record_planner_usage(prov)
            if self.task:
                self.task.record_model(f"{prov}: {model or 'default'}" + (f" ({effort})" if effort else ""), cloud=True)
            for path, old, new in self.ws.changes_since(snap):
                lines, added, removed, more = diff_lines(old, new if new is not None else "")
                self.add(type="diff", path=path, new_file=old is None, deleted=new is None, added=added,
                         removed=removed, lines=lines, more=more, status="applied")
                self.task.changed.setdefault(path, old)
                self.send({"op": "changed", "task": self.task.id, "files": sorted(self.task.changed)})
            self.update(item, status="done")
            return reply or "(no reply)"
        except Exception as e:
            self.update(item, status="error")
            return f"error from {prov}: {e}"
        finally:
            self.sub = False

    def login_turn(self, text, solo=False, planner_id=None, media_items=None, effort=None, prior=""):
        """Cloud CLI planner: hybrid (Mix) or working alone (cloud)."""
        p = planner_id or self.planner
        t = self.task
        label = planners.PLANNERS[p]
        key = p + (":solo" if solo else "")
        text = self._with_missing_context(t, key, text, prior=prior, has_session=bool(t.sessions.get(key)))
        p_info = self._providers_summary(p)
        c_ratio = self.project_cloud_ratio.get(os.path.realpath(t.workspace), 10)
        imgs = [m["path"] for m in (media_items or []) if str(m.get("mime", "")).startswith("image/")]
        chat = planners.Planner(p, t.workspace,
                                model=self.planner_models.get(p) or None,
                                effort=effort or self.planner_efforts.get(p) or None,
                                session=t.sessions.get(key), solo=solo, allow_shell=self.mode == "auto",
                                providers_info=p_info, cloud_ratio=c_ratio, images=imgs)
        self.planner_chat = chat
        who = {"claude-code": "claude", "codex": "codex", "agy": "agy",
               "codebuddy": "codebuddy", "tcloud": "tcloud"}.get(p, p)
        note = [None]
        snap = [None]

        def before_turn():  # the tool edits on its own: compare the workspace around each of its turns
            snap[0] = self.ws.snapshot()
            first = not any(it["type"] == "assistant" for it in t.items[-3:]) and note[0] is None
            verb = "working" if solo or first else "at work"
            note[0] = self.add(type="note", text=f"{label} is {verb} ...", status="running")

        def after_turn():
            self._record_planner_usage(p)
            if note[0] is not None:
                self.update(note[0], status="done", text=f"{label}")
                note[0] = None
            for path, old, new in self.ws.changes_since(snap[0]):
                lines, added, removed, more = diff_lines(old, new if new is not None else "")
                self.add(type="diff", path=path, new_file=old is None, deleted=new is None, added=added,
                         removed=removed, lines=lines, more=more, status="applied")
                t.changed.setdefault(path, old)
                self.send({"op": "changed", "task": t.id, "files": sorted(t.changed)})

        try:
            planners.run(chat, text, self.delegate, lambda reply: self.add(type="assistant", who=who, text=reply),
                         lambda: self.stop, on_plan=self.show_plan, before_turn=before_turn, after_turn=after_turn,
                         delegate_cloud=self.delegate_cloud)
        finally:
            if chat.session:
                t.sessions[key] = chat.session
            t.session_upto[key] = len(t.items)
            self.planner_chat = None
            if note[0] is not None:
                self.update(note[0], status="done")

    # --- one request ---

    def _save_media(self, task, media_list):
        import re
        import shutil
        saved = []
        if not media_list:
            return saved
        up_dir = os.path.join(task.workspace, ".sicode", "uploads")
        os.makedirs(up_dir, exist_ok=True)
        ts = int(time.time() * 1000)
        for i, m in enumerate(media_list):
            if not isinstance(m, dict):
                continue
            name = re.sub(r"[^A-Za-z0-9._-]", "_", str(m.get("name") or f"media_{i}"))
            mime = str(m.get("mime") or "application/octet-stream")
            abs_p = os.path.join(up_dir, f"{ts}_{i}_{name}")
            src_path = m.get("path")
            if src_path and os.path.isfile(src_path):
                try:
                    if os.path.normcase(os.path.dirname(os.path.realpath(src_path))) == os.path.normcase(os.path.realpath(up_dir)):
                        abs_p = src_path
                    else:
                        shutil.copy2(src_path, abs_p)
                    saved.append({"name": name, "mime": mime, "path": abs_p, "rel": os.path.relpath(abs_p, task.workspace)})
                    continue
                except OSError:
                    continue
            raw_b64 = str(m.get("data_b64") or "")
            if "," in raw_b64 and raw_b64.startswith("data:"):
                raw_b64 = raw_b64.split(",", 1)[1]
            if not raw_b64:
                continue
            try:
                with open(abs_p, "wb") as f:
                    f.write(base64.b64decode(raw_b64))
                saved.append({"name": name, "mime": mime, "path": abs_p, "rel": os.path.relpath(abs_p, task.workspace)})
            except (OSError, ValueError):
                continue
        return saved

    def attach(self, text, media_items=None):
        import re
        out = text
        for ref in dict.fromkeys(re.findall(r"(?<!\S)@([^\s@]+)", text)):
            try:
                p = self.ws.path(ref)
            except ValueError:
                continue
            if os.path.isfile(p):
                mime = MEDIA_EXTS.get(os.path.splitext(p)[1].lower())
                if mime:
                    out += f"\n\n<attached_media path=\"{self.ws.rel(p)}\" mime=\"{mime}\" />"
                else:
                    with open(p, encoding="utf-8", errors="replace") as f:
                        out += f"\n\n<file path=\"{self.ws.rel(p)}\">\n{clip(f.read())}\n</file>"
        for m in (media_items or []):
            out += f"\n\n<attached_media path=\"{m['rel']}\" mime=\"{m['mime']}\" />"
        return out

    def work(self, task, text, route, run_id=None, media=None, run_ctx=None):
        self._ctx.run = run_ctx or {
            "task": task, "ws": None, "stop": False, "run_id": run_id,
            "cmd_item": None, "tool_item": None, "sub": False, "by": "",
            "planner_chat": None, "monitor_chat": None,
        }
        self.task, self.stop, self.sub, self.cmd_item = task, False, False, None
        task.started = time.time()
        self.ws = Workspace(
            task.workspace, self.approve_command, self.approve_edit, self.show_plan,
            should_stop=lambda: self.stop or (run_id is not None and self.active.get(task.id, {}).get("run_id") != run_id),
        )
        self.ws.begin_turn()
        media_before = _scan_media_files(self.ws.root)
        turn_item_start = len(task.items)
        t0 = time.monotonic()
        tokens_before = self.usage["local"] + self.usage["in"] + self.usage["out"] + self.usage["cloud_est"]
        c_ratio = 0 if task.orbit_mode else self.project_cloud_ratio.get(os.path.realpath(task.workspace), 10)
        used_p, used_ef, ok = "local", self.a.worker_effort, False
        prompt_text = text
        try:
            if task.orbit_mode:
                route = "local"
                if media:
                    raise ValueError(orbit.TEXT_ONLY)
            prior = task.transcript()
            media_items = self._save_media(task, media)
            if media_items and route == "local":
                route = "hybrid"
                self.add(type="note", text="Media attached: routing to multimodal Cloud AI (local model is text-only).")
            self.by = "c" if route == "hybrid" else ""  # hybrid: every step is marked with who did it
            ui_media = [{"name": m["name"], "mime": m["mime"], "rel": m["rel"]} for m in media_items]
            if text == "/compact":
                self.compact()
                ok = True
                return
            if text == "/init":
                text = INIT_REQUEST
                self.add(type="user", text="Write the project notes (SICODE.md)", route=route)
            else:
                self.add(type="user", text=text, route=route, **({"media": ui_media} if ui_media else {}))
            if task.title == "New task":
                task.title = text.strip().splitlines()[0][:70]
            self.push_state()
            if route == "cloud" and self.engine is not None and len(self.active) <= 1:
                self.unload_engine()
                self.add(type="note", text="Cloud 100%: unloaded local model to free RAM and VRAM.")
                self.push_state()
            prompt_text = self.attach(text, media_items=media_items)
            if route in ("hybrid", "cloud"):
                active_p, active_ef = self._active_planner(route, text, media=media_items, cloud_ratio=c_ratio)
                used_p, used_ef = active_p, active_ef
                if active_p != "api":
                    self.login_turn(prompt_text, solo=route == "cloud", planner_id=active_p,
                                    media_items=media_items, effort=active_ef, prior=prior)
                else:
                    self._record_planner_usage("api")
                    self.claude_turn(prompt_text, solo=route == "cloud", media_items=media_items, prior=prior)
            else:
                if task.orbit_mode:
                    prompt_text = orbit.ProjectMemory(self.ws.root).with_context(prompt_text)
                self.local_turn(prompt_text, prior)
            ok = True
        except KeyboardInterrupt:
            if run_id is None or self.active.get(task.id, {}).get("run_id") == run_id:
                self.add(type="note", text="Stopped.")
        except Exception as e:  # shown in the task instead of killing the worker thread
            if run_id is None or self.active.get(task.id, {}).get("run_id") == run_id:
                self.add(type="error", text=str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}")
        finally:
            media_after = _scan_media_files(self.ws.root)
            generated = [
                {"name": os.path.basename(rel), "mime": mime, "rel": rel}
                for rel, (mtime, sz, mime) in sorted(media_after.items())
                if sz > 0 and media_before.get(rel) != (mtime, sz, mime)
            ]
            if generated:
                target = next(
                    (it for it in reversed(task.items[turn_item_start:]) if it.get("type") == "assistant"),
                    None,
                )
                if target is not None:
                    existing = list(target.get("media") or [])
                    seen_rel = {m.get("rel") for m in existing}
                    merged = existing + [m for m in generated if m["rel"] not in seen_rel]
                    self.update(target, media=merged)
                else:
                    self.add(type="assistant", who="local" if route == "local" else used_p, text="", media=generated)
            if route in ("hybrid", "cloud") and used_p != "api":
                reply_chars = sum(len(str(it.get("text", ""))) for it in task.items[-4:] if it.get("type") == "assistant")
                self.usage["cloud_est"] += max(200, (len(prompt_text) + reply_chars) // 4)
            tokens_after = self.usage["local"] + self.usage["in"] + self.usage["out"] + self.usage["cloud_est"]
            delta_tok = max(0, tokens_after - tokens_before)
            cost, _ = self.ml.observe(
                used_p, used_ef, text, media if media else None, c_ratio, ok,
                max(0.1, time.monotonic() - t0), delta_tok,
            )
            self.usage["cost_usd"] += cost
            if used_p == "local":
                lm_name = next((m["label"] for m in local_models() if os.path.normcase(m["path"]) ==
                                os.path.normcase(self.a.worker_model)), os.path.basename(self.a.worker_model))
                m_label = f"local: {lm_name}"
            else:
                m_id = self.a.model if used_p == "api" else (self.planner_models.get(used_p) or "default")
                m_label = f"{used_p}: {m_id}" + (f" ({used_ef})" if used_ef else "")
            task.record_model(m_label, tokens=delta_tok, cost=cost, cloud=(used_p != "local"))
            with self.lock:
                if run_id is not None and self.active.get(task.id, {}).get("run_id") != run_id:
                    return
                if task.started is not None:
                    task.elapsed += max(0.0, time.time() - task.started)
                    task.started = None
                for it in task.items:
                    if it.get("status") in ("pending", "running"):
                        self.update(it, status="stopped")
                if self.ws.backups:
                    task.undo.append((text.strip().splitlines()[0][:60], self.ws.backups))
                try:
                    task.save()
                except OSError:
                    pass
                if self.active.get(task.id) is self._ctx.run:
                    self.active.pop(task.id, None)
            self.push_state()

    def _start_work(self, task, text, route, media=None, restarts=0):
        with self.lock:
            if task.id in self.active:
                return False
            if task.orbit_mode:
                if media:
                    raise ValueError(orbit.TEXT_ONLY)
                route = "local"
            self.run_id += 1
            rid = self.run_id
            run_ctx = {
                "task": task, "ws": None, "stop": False, "run_id": rid,
                "cmd_item": None, "tool_item": None, "sub": False, "by": "",
                "planner_chat": None, "monitor_chat": None, "restarts": restarts,
            }
            self.active[task.id] = run_ctx
            task.started = time.time()
        self.push_state()
        route = {"claude": "hybrid", "mix": "hybrid"}.get(route, route)  # "claude": pages before 0.2.1
        route = route if route in ("hybrid", "cloud") else "local"
        threading.Thread(target=self.work, args=(task, text, route, rid, media, run_ctx), daemon=True).start()
        return True

    def force_stop(self, task_id=None):
        with self.lock:
            self.run_id += 1
            targets = [task_id] if (task_id and task_id in self.active) else list(self.active.keys())
            if not targets:
                for ev in list(self.waiting.values()):
                    ev[1] = "no"
                    ev[0].set()
            for tid in targets:
                ctx = self.active.get(tid)
                if not ctx:
                    continue
                ctx["stop"] = True
                if ctx.get("ws"):
                    try:
                        ctx["ws"].kill_command()
                    except Exception:
                        pass
                if ctx.get("planner_chat"):
                    try:
                        ctx["planner_chat"].stop()
                    except Exception:
                        pass
                if ctx.get("monitor_chat"):
                    try:
                        ctx["monitor_chat"].stop()
                    except Exception:
                        pass
            for ev in list(self.waiting.values()):
                ev[1] = "no"
                ev[0].set()
            if self.engine and (task_id is None or self.engine_task == task_id):
                try:
                    self.engine.close()
                except Exception:
                    pass
                self.engine = None
                self.engine_task = None
            for tid in targets:
                t = self.tasks.get(tid)
                if t:
                    if t.started is not None:
                        t.elapsed += max(0.0, time.time() - t.started)
                        t.started = None
                    for it in t.items:
                        if it.get("status") in ("pending", "running"):
                            it["status"] = "stopped"
                    it_note = {"id": uuid.uuid4().hex[:8], "type": "note", "text": "Force stopped."}
                    t.items.append(it_note)
                    t.rev += 1
                    self.send({"op": "item", "task": t.id, "item": it_note})
                    try:
                        t.save()
                    except OSError:
                        pass
                self.active.pop(tid, None)
        self.push_state()

    def _sim_defaults(self, ws_root):
        suggested_cmd, suggested_file = "", ""
        pkg = os.path.join(ws_root, "package.json")
        if os.path.isfile(pkg):
            try:
                with open(pkg, encoding="utf-8", errors="replace") as f:
                    scripts = (json.load(f).get("scripts") or {})
                if "dev" in scripts:
                    suggested_cmd = "npm run dev"
                elif "start" in scripts:
                    suggested_cmd = "npm start"
            except (OSError, ValueError):
                pass
        for rel in ("index.html", "dist/index.html", "public/index.html",
                    "docs/neon_vector_arena.html", "docs/vulkan_shader_architecture.html"):
            if os.path.isfile(os.path.join(ws_root, rel)):
                suggested_file = rel
                break
        if not suggested_file and os.path.isdir(os.path.join(ws_root, "docs")):
            for fn in sorted(os.listdir(os.path.join(ws_root, "docs"))):
                if fn.endswith(".html"):
                    suggested_file = "docs/" + fn
                    break
        if not suggested_cmd and suggested_file:
            # -u: the "Serving HTTP on ... port N" line must reach the pipe at once, the port is read from it
            suggested_cmd = f'"{sys.executable}" -u -m http.server 0 --bind 127.0.0.1'
        return suggested_cmd, suggested_file

    def sim_stop_all(self):
        from .tools import _kill_tree
        with self.lock:
            procs = [e["proc"] for e in self.sim_procs.values() if e["proc"].poll() is None]
        for proc in procs:
            _kill_tree(proc.pid)

    def sim_status(self, task_id):
        t = self.tasks.get(task_id)
        if not t:
            return {"error": "no such task"}
        sug_cmd, sug_file = self._sim_defaults(t.workspace)
        with self.lock:
            entry = self.sim_procs.get(task_id)
            if not entry:
                return {"running": False, "cmd": "", "url": "", "logs": "",
                        "suggested_cmd": sug_cmd, "suggested_file": sug_file}
            running = entry["proc"].poll() is None
            return {"running": running, "cmd": entry["cmd"], "url": entry["url"],
                    "logs": entry["logs"][-6000:], "suggested_cmd": sug_cmd, "suggested_file": sug_file}

    def sim_stop(self, task_id):
        with self.lock:
            entry = self.sim_procs.get(task_id)
            if entry and entry["proc"].poll() is None:
                from .tools import _kill_tree
                _kill_tree(entry["proc"].pid)
        return self.sim_status(task_id)

    def sim_start(self, task_id, cmd):
        t = self.tasks.get(task_id)
        if not t:
            return {"error": "no such task"}
        cmd = (cmd or "").strip()
        sug_cmd, sug_file = self._sim_defaults(t.workspace)
        if not cmd:
            cmd = sug_cmd
        if not cmd:
            return {"error": "no command specified"}
        # the built-in static server serves the folder: open the suggested page, not a directory listing
        start_path = sug_file if "http.server" in cmd and sug_file != "index.html" else ""
        self.sim_stop(task_id)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        kw = {"shell": True, "cwd": t.workspace, "stdin": subprocess.DEVNULL,
              "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
        if os.name == "nt":
            kw["creationflags"] = flags
        else:
            kw["start_new_session"] = True
        proc = subprocess.Popen(cmd, **kw)
        entry = {"proc": proc, "cmd": cmd, "url": "", "path": start_path, "logs": f"$ {cmd}\n"}
        with self.lock:
            self.sim_procs[task_id] = entry

        def _reader():
            ansi = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
            url_re = re.compile(r"https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0):\d+[^\s\"'<>]*")
            http_srv_re = re.compile(r"Serving HTTP on .*? port (\d+)")
            try:
                for raw in iter(proc.stdout.readline, b""):
                    line = ansi.sub("", raw.decode("utf-8", errors="replace"))
                    with self.lock:
                        entry["logs"] = (entry["logs"] + line)[-12000:]
                        if not entry["url"]:
                            m2 = http_srv_re.search(line)
                            m = url_re.search(line)
                            if m2:
                                entry["url"] = f"http://127.0.0.1:{m2.group(1)}/" + entry["path"]
                            elif m:
                                entry["url"] = m.group(0).rstrip(").,;").replace("0.0.0.0", "127.0.0.1")
            except Exception:
                pass

        threading.Thread(target=_reader, daemon=True).start()
        return self.sim_status(task_id)

    # --- what the page asks for ---

    def _orbit_command(self, task, command):
        memory = orbit.ProjectMemory(task.workspace)
        action, _, arg = command.strip().partition(" ")
        if action == "disk":
            prompt = orbit.disk_optimization_prompt(arg, workspace_root=task.workspace)
            title = orbit.disk_task_title(arg, workspace_root=task.workspace)
            created_id = None
            with self.lock:
                if task.items or task.id in self.active:
                    target = Task(task.workspace)
                    target.orbit_mode = True
                    target.title = title
                    target.save()
                    self.tasks[target.id] = target
                    created_id = target.id
                else:
                    target = task
                    prev_mode, prev_title = target.orbit_mode, target.title
                    target.orbit_mode = True
                    target.title = title
                    try:
                        target.save()
                    except OSError:
                        target.orbit_mode, target.title = prev_mode, prev_title
                        raise
                self._start_work(target, prompt, "local")
            self.push_state()
            return "Started local disk & memory optimization scan.", created_id
        if action not in ("on", "run", "goal", "remember"):
            return memory.command(command), None
        goal = memory.goal(arg.strip()) if action == "run" else None
        with self.lock:
            if task.id in self.active:
                raise ValueError("Wait for the current request to finish before starting Orbit.")
            message = memory.command(command) if action in ("goal", "remember") else "Orbit is local only."
            # Keep this transcript local across follow-ups, restarts and later server sessions.
            if not task.orbit_mode:
                task.orbit_mode = True
                try:
                    task.save()
                except OSError:
                    task.orbit_mode = False
                    raise
            if goal:
                self._start_work(task, goal, "local")
                return "Started local work on this goal.", None
        self.push_state()
        return message, None

    def api(self, path, q, body):
        if path == "/api/state":
            return self.state()
        if path == "/api/unload":
            unloaded = self.engine is not None
            if unloaded:
                self.unload_engine()
                self.push_state()
                self.send({"op": "sys", "sys": self.sys()})
            return {"ok": True, "unloaded": unloaded}
        if path == "/api/backend":
            b = str(body.get("backend") or "").strip().lower()
            if b not in ("vulkan", "cuda", "cpu"):
                return {"error": "unknown backend"}
            changed = b != self.a.backend
            self.a.backend = b
            try:
                save_config(backend=b)
            except OSError:
                pass
            if changed and self.engine is not None:
                self.unload_engine()
            self.push_state()
            self.send({"op": "sys", "sys": self.sys()})
            return {"ok": True, "backend": b}
        if path == "/api/check-update":
            from . import updater
            return updater.check_update()
        if path == "/api/update":
            from . import updater
            return updater.apply_update(body.get("wheel_url"))
        if path == "/api/sim-status":
            return self.sim_status(q.get("task", "") or body.get("task", ""))
        if path == "/api/sim-start":
            return self.sim_start(body.get("task", ""), body.get("cmd", ""))
        if path == "/api/sim-stop":
            return self.sim_stop(body.get("task", ""))
        if path == "/api/task":
            t = self.tasks.get(q.get("id", ""))
            if not t:
                return {"error": "no such task"}
            return {**t.head(), "rev": t.rev, "items": t.items, "changed": sorted(t.changed), "undo": len(t.undo)}
        if path == "/api/orbit":
            t = self.tasks.get(body.get("task") or q.get("task", ""))
            if not t:
                return {"error": "No such task."}
            memory = orbit.ProjectMemory(t.workspace)
            message, created_id = "", None
            if "command" in body:
                command = body["command"]
                if not isinstance(command, str):
                    return {"error": "Expected an Orbit command."}
                message, created_id = self._orbit_command(t, command)
            target_task = self.tasks.get(created_id, t) if created_id else t
            res = {"entries": memory.entries(check_files=True), "message": message, "orbit_mode": target_task.orbit_mode}
            if created_id:
                res["created_task"] = created_id
            return res
        if path == "/api/new":
            root = os.path.realpath(body.get("workspace") or self.a.dir)
            if not os.path.isdir(root):
                return {"error": f"{root} is not a folder"}
            t = Task(root)
            self.tasks[t.id] = t
            self.push_state()
            return t.head()
        if path == "/api/send":
            t = self.tasks.get(body.get("task", ""))
            text = (body.get("text") or "").strip()
            media = body.get("media") or []
            if not t or (not text and not media):
                return {"error": "nothing to send"}
            capture = orbit.capture_request(text)
            if media and (t.orbit_mode or capture is not None):
                return {"error": orbit.TEXT_ONLY}
            if capture is not None:
                return {"orbit_message": self._orbit_command(t, capture)[0]}
            if not text and media:
                text = "Please inspect the attached media."
            if not self._start_work(t, text, body.get("route"), media=media):
                return {"error": "another request is still running"}
            return {"ok": True}
        if path == "/api/clipboard-media":
            t = self.tasks.get(body.get("task", ""))
            ws = t.workspace if t else self.a.dir
            items = read_clipboard_media(os.path.join(ws, ".sicode", "uploads"))
            out = []
            for it in items:
                item = {"name": it["name"], "mime": it["mime"], "path": it["path"]}
                if it["mime"].startswith("image/") and os.path.getsize(it["path"]) <= 8_000_000:
                    with open(it["path"], "rb") as f:
                        item["data_b64"] = f"data:{it['mime']};base64," + base64.b64encode(f.read()).decode("ascii")
                out.append(item)
            return {"items": out}
        if path == "/api/stop":
            tid = body.get("task") or self.busy
            ctx = self.active.get(tid) if tid else None
            if ctx:
                ctx["stop"] = True
                if ctx.get("ws"):
                    ctx["ws"].kill_command()
                if self.engine and self.engine_task == tid:
                    self.engine.interrupt()
                if ctx.get("planner_chat"):
                    ctx["planner_chat"].stop()
            return {"ok": bool(ctx)}
        if path == "/api/force-stop":
            self.force_stop(body.get("task"))
            return {"ok": True}
        if path == "/api/restart":
            t = self.tasks.get(body.get("task", "")) or (self.tasks.get(self.busy) if self.busy else None)
            if not t:
                return {"error": "no such task"}
            last_user = next((it for it in reversed(t.items) if it.get("type") == "user"), None)
            text = (body.get("text") or (last_user.get("text") if last_user else "") or "").strip()
            if not text:
                return {"error": "nothing to restart"}
            route = body.get("route") or (last_user.get("route") if last_user else "local")
            if t.id in self.active:
                self.force_stop(t.id)
            self._start_work(t, text, route)
            return {"ok": True}
        if path == "/api/approve":
            ev = self.waiting.get(body.get("id"))
            if ev:
                ev[1] = body.get("answer", "no")
                ev[0].set()
            return {"ok": bool(ev)}
        if path == "/api/mode":
            if body.get("mode") in MODES:
                self.mode = body["mode"]
            self.push_state()
            return {"mode": self.mode}
        if path == "/api/watchdog":
            try:
                mins = max(0.0, float(body.get("minutes", 0)))
            except (TypeError, ValueError):
                return {"error": "invalid minutes"}
            self.watchdog_minutes = mins
            try:
                save_config(watchdog_minutes=mins)
            except OSError:
                pass
            self.push_state()
            return {"watchdog_minutes": self.watchdog_minutes}
        if path == "/api/planners":
            if "enabled" in body and isinstance(body["enabled"], dict):
                for k, v in body["enabled"].items():
                    if k in planners.PLANNERS:
                        self.enabled_planners[k] = bool(v)
            if "quota" in body and isinstance(body["quota"], dict):
                eff_now = self._effective_usage()
                for k, v in body["quota"].items():
                    if k in planners.PLANNERS:
                        try:
                            q = max(0.0, min(100.0, float(v)))
                            entry = self.planner_usage.setdefault(k, {"used": 0, "quota_left": 100.0, "quota_manual": False})
                            if abs(q - float(eff_now.get(k, {}).get("quota_left", 100.0))) > 0.01:
                                entry["quota_left"] = q
                                entry["quota_manual"] = True
                        except (TypeError, ValueError):
                            pass
            if "mix_auto" in body:
                self.mix_auto = bool(body["mix_auto"])
            try:
                save_config(enabled_planners=self.enabled_planners, planner_usage=self.planner_usage,
                            mix_auto=self.mix_auto)
            except OSError:
                pass
            self.push_state()
            return {"enabled_planners": self.enabled_planners, "planner_usage": self.planner_usage,
                    "mix_auto": self.mix_auto}
        if path == "/api/project-mix":
            ws = os.path.realpath(body.get("workspace") or self.a.dir)
            try:
                ratio = max(0, min(100, int(body.get("ratio", 10))))
            except (TypeError, ValueError):
                return {"error": "invalid ratio"}
            self.project_cloud_ratio[ws] = ratio
            if ratio >= 100 and not self.busy and self.engine is not None:
                self.unload_engine()
            try:
                save_config(project_cloud_ratio=self.project_cloud_ratio)
            except OSError:
                pass
            self.push_state()
            return {"workspace": ws, "ratio": ratio}
        if path == "/api/model":
            p = body.get("planner")
            if p in planners.PLANNERS and p != "api":
                if "model" in body:
                    self.planner_models[p] = str(body["model"] or "")
                if "effort" in body:
                    self.planner_efforts[p] = str(body["effort"] or "")
                try:
                    save_config(planner_models=self.planner_models, planner_efforts=self.planner_efforts)
                except OSError:
                    pass
                self.push_state()
                return {"model": self.planner_models.get(p, ""), "effort": self.planner_efforts.get(p, "")}
            if body.get("model"):
                self.a.model = MODEL_ALIASES.get(body["model"].lower(), body["model"])
            if body.get("effort") in ("low", "medium", "high", "xhigh", "max"):
                self.a.effort = body["effort"]
            self.push_state()
            return {"model": self.a.model, "effort": self.a.effort}
        if path == "/api/localmodel":
            chosen = next((m for m in local_models((self.a.worker_model,)) if m["path"] == body.get("path")), None)
            if not chosen:
                return {"error": "that model is not installed"}
            changed = os.path.normcase(chosen["path"]) != os.path.normcase(self.a.worker_model)
            with self.lock:
                if changed and self.busy:
                    return {"error": "a request is running; change the local model when it has finished"}
                self.a.worker_model = chosen["path"]
                if changed and self.engine:  # the next request loads the chosen model
                    self.engine.close()
                    self.engine, self.engine_task, self.local_open = None, None, False
            try:
                save_config(local_model=chosen["path"])
            except OSError:
                pass
            self.push_state()
            return {"path": chosen["path"], "changed": changed}
        if path == "/api/ramcap":
            try:
                gb = max(0.0, float(body.get("gb") or 0))
            except (TypeError, ValueError):
                return {"error": "not a number"}
            rmax = max_ram_cap_gb()
            if gb > 0 and rmax > 0:
                gb = min(gb, rmax)
            changed = gb != ram_cap(self.a)
            self.a.ram_cap = gb
            try:
                save_config(ram_cap_gb=gb)
            except OSError:
                pass
            reloaded = False
            with self.lock:
                if changed and self.engine and not self.busy:
                    self.engine.close()
                    self.engine, self.engine_task, self.local_open = None, None, False
                    reloaded = True
            self.push_state()
            return {"gb": gb, "max_gb": rmax, "reloaded": reloaded, "pending": changed and bool(self.engine)}
        if path == "/api/vramcap":
            try:
                gb = max(0.0, float(body.get("gb") or 0))
            except (TypeError, ValueError):
                return {"error": "not a number"}
            changed = gb != vram_cap(self.a)
            self.a.vram_cap = gb
            try:
                save_config(vram_cap_gb=gb)
            except OSError:
                pass
            reloaded = False
            with self.lock:
                if changed and self.engine and not self.busy:  # the cap is applied when the model loads
                    self.engine.close()
                    self.engine, self.engine_task, self.local_open = None, None, False
                    reloaded = True
            self.push_state()
            return {"gb": gb, "reloaded": reloaded, "pending": changed and bool(self.engine)}
        if path == "/api/planner":
            if body.get("planner") in planners.PLANNERS:
                self.planner = body["planner"]
                try:
                    save_config(planner=self.planner)
                except OSError:
                    pass
            self.push_state()
            return {"planner": self.planner}
        if path == "/api/key":
            key = (body.get("key") or "").strip()
            if not key:
                return {"error": "empty key"}
            os.environ["ANTHROPIC_API_KEY"] = key
            self.client = None
            try:
                save_config(anthropic_api_key=key)
            except OSError:
                pass
            self.push_state()
            return {"ok": True}
        if path == "/api/undo":
            t = self.tasks.get(body.get("task", ""))
            if not t or self.busy or not t.undo:
                return {"error": "nothing to undo"}
            label, backups = t.undo.pop()
            ws = Workspace(t.workspace, lambda c: False)
            files = ws.restore(backups)
            self.task = t
            self.add(type="note", text=f"Put back {', '.join(files)} (changed by: {label}).")
            t.save()
            return {"ok": True, "undo": len(t.undo)}
        if path == "/api/delete":
            t = self.tasks.get(body.get("task", ""))
            if not t or self.busy == t.id:
                return {"error": "cannot delete this task now"}
            del self.tasks[t.id]
            try:
                os.remove(os.path.join(TASKS_DIR, t.id + ".json"))
            except OSError:
                pass
            self.push_state()
            return {"ok": True}
        if path == "/api/tree":
            t = self.tasks.get(q.get("task", ""))
            root = t.workspace if t else os.path.realpath(self.a.dir)
            ws = Workspace(root, lambda c: False)
            d = ws.path(q.get("path", "") or ".")
            out = []
            for name in sorted(os.listdir(d), key=str.lower)[:600]:
                full = os.path.join(d, name)
                is_dir = os.path.isdir(full)
                if is_dir and name in SKIP_DIRS:
                    continue
                out.append({"name": name, "dir": is_dir, "path": ws.rel(full)})
            out.sort(key=lambda e: (not e["dir"], e["name"].lower()))
            return {"entries": out}
        if path == "/api/file":
            t = self.tasks.get(q.get("task", ""))
            ws = Workspace(t.workspace if t else self.a.dir, lambda c: False)
            p = ws.path(q.get("path", ""))
            if os.path.getsize(p) > 2_000_000:
                return {"path": ws.rel(p), "text": "[file larger than 2 MB]"}
            with open(p, "rb") as f:
                raw = f.read()
            if b"\0" in raw[:4000]:
                return {"path": ws.rel(p), "text": "[binary file]"}
            text = raw.decode("utf-8", errors="replace")
            before = t.changed.get(ws.rel(p), False) if t else False
            lines = diff_lines(before, text)[0] if before is not False else None
            return {"path": ws.rel(p), "text": text[:400000], "diff": lines}
        if path == "/api/dirs":
            p = q.get("path", "")
            if p == "::drives" or (not p and os.name != "nt" and False):
                drives = [f"{c}:\\" for c in string.ascii_uppercase if os.path.isdir(f"{c}:\\")]
                return {"path": "", "parent": None, "dirs": [{"name": d, "path": d} for d in drives]}
            p = os.path.realpath(p or self.a.dir)
            parent = os.path.dirname(p)
            if parent == p:
                parent = "::drives" if os.name == "nt" else None
            dirs = []
            try:
                for name in sorted(os.listdir(p), key=str.lower):
                    if not name.startswith(("$", ".")) and os.path.isdir(os.path.join(p, name)):
                        dirs.append({"name": name, "path": os.path.join(p, name)})
            except OSError as e:
                return {"path": p, "parent": parent, "dirs": [], "error": str(e)}
            files = []
            try:
                files = [n for n in sorted(os.listdir(p), key=str.lower) if os.path.isfile(os.path.join(p, n))]
            except OSError:
                pass
            return {"path": p, "parent": parent, "dirs": dirs[:800], "files": files[:200],
                    "more": max(0, len(files) - 200)}
        if path == "/api/pickdir":
            return pick_folder(body.get("start") or self.a.dir)
        return None


PICKER = """import sys, tkinter, tkinter.filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes('-topmost', True)
print(tkinter.filedialog.askdirectory(initialdir=sys.argv[1], title='SiCode: choose the working folder', mustexist=True))
"""


def pick_folder(start):
    """Opens the system's folder dialog on this computer (the page runs on it too). {path} or {error}."""
    import subprocess
    import sys
    try:
        r = subprocess.run([sys.executable, "-c", PICKER, start if os.path.isdir(start) else os.path.expanduser("~")],
                           capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": f"the folder dialog could not be opened: {e}"}
    chosen = r.stdout.strip()
    if r.returncode != 0:
        return {"error": "the folder dialog could not be opened (Python's tkinter is missing?)"}
    return {"path": os.path.realpath(chosen)} if chosen else {"path": ""}


def make_handler(web, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def allowed(self, q):
            # only this machine's own page: the right Host (no DNS rebinding) and the token from the printed URL
            host = (self.headers.get("Host") or "").split(":")[0]
            given = self.headers.get("X-SiCode-Token") or q.get("t", "")
            return host in ("127.0.0.1", "localhost") and secrets.compare_digest(given, token)

        def handle_any(self, body):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    return self.reply(200, f.read(), "text/html; charset=utf-8")
            if u.path.startswith("/preview/"):
                # /preview/<preview token>/<task>/<path in the workspace>
                host = (self.headers.get("Host") or "").split(":")[0]
                parts = unquote(u.path[len("/preview/"):]).split("/", 2)
                if host not in ("127.0.0.1", "localhost") or len(parts) < 2 or \
                        not secrets.compare_digest(parts[0], web.preview_token):
                    return self.reply(403, {"error": "not allowed"})
                rel = parts[2] if len(parts) > 2 else ""
                t = web.tasks.get(parts[1])
                if not t:
                    return self.reply(404, {"error": "no such task"})
                root = os.path.realpath(t.workspace)
                target = os.path.realpath(os.path.join(root, rel or "index.html"))
                if os.path.isdir(target):
                    target = os.path.join(target, "index.html")
                if not target.startswith(root + os.sep) or not os.path.isfile(target):
                    return self.reply(404, {"error": "file not found"})
                ctype = mimetypes.guess_type(target)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                    ctype += "; charset=utf-8"
                with open(target, "rb") as f:
                    return self.reply(200, f.read(), ctype)
            if not self.allowed(q):
                return self.reply(403, {"error": "open the address SiCode printed when it started (it carries the "
                                                 "access token)"})
            if u.path == "/api/events":
                return self.events()
            if u.path == "/api/media":
                return self.serve_media(q)
            try:
                out = web.api(u.path, q, body)
            except (OSError, ValueError) as e:
                out = {"error": str(e)}
            if out is None:
                return self.reply(404, {"error": "not found"})
            self.reply(200, out)

        def serve_media(self, q):
            t = web.tasks.get(q.get("task", ""))
            ws = Workspace(t.workspace if t else web.a.dir, lambda c: False)
            try:
                p = ws.path(q.get("path", ""))
            except (OSError, ValueError) as e:
                return self.reply(400, {"error": str(e)})
            if not os.path.isfile(p):
                return self.reply(404, {"error": "not found"})
            ext = os.path.splitext(p)[1].lower()
            mime = MEDIA_EXTS.get(ext) or STAGE_EXTS.get(ext)
            if not mime:
                return self.reply(403, {"error": "unsupported media type"})
            size = os.path.getsize(p)
            rng = self.headers.get("Range")
            start, end, status = 0, max(0, size - 1), 200
            if rng and rng.startswith("bytes=") and size > 0:
                spec = rng[6:].split(",", 1)[0].strip()
                if "-" in spec:
                    a_s, b_s = spec.split("-", 1)
                    if a_s == "" and b_s.isdigit():
                        start = max(0, size - int(b_s))
                    elif a_s.isdigit():
                        start = int(a_s)
                        if b_s.isdigit():
                            end = min(size - 1, int(b_s))
                    if start <= end < size:
                        status = 206
                    else:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
            length = (end - start + 1) if size > 0 else 0
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if length > 0:
                try:
                    with open(p, "rb") as f:
                        f.seek(start)
                        rem = length
                        while rem > 0:
                            chunk = f.read(min(65536, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        def events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            qu = queue.Queue()
            with web.lock:
                web.subs.append(qu)
                qu.put(json.dumps({"op": "state", "state": web.state()}))
                qu.put(json.dumps({"op": "sys", "sys": web.sys()}))
            try:
                while True:
                    try:
                        data = qu.get(timeout=15)
                        self.wfile.write(b"data: " + data.encode("utf-8") + b"\n\n")
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                with web.lock:
                    web.subs.remove(qu)

        def do_GET(self):
            self.handle_any({})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            self.handle_any(body if isinstance(body, dict) else {})

    return Handler


class _Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _bind_server(port, handler_cls):
    """Bind on `port`, or fall back to the next free port (then OS-assigned) if occupied."""
    if port == 0:
        return _Server(("127.0.0.1", 0), handler_cls)
    for candidate in list(range(port, min(port + 20, 65536))) + [0]:
        try:
            return _Server(("127.0.0.1", candidate), handler_cls)
        except OSError:
            continue
    return _Server(("127.0.0.1", 0), handler_cls)


def serve(a):
    load_saved_key()
    cfg = load_config()
    token = cfg.get("web_token")
    if not token:
        token = secrets.token_urlsafe(18)
        try:
            save_config(web_token=token)
        except OSError:
            pass
    web = Web(a)
    threading.Thread(target=web.tick, daemon=True).start()
    server = _bind_server(a.port, make_handler(web, token))
    if a.port and server.server_address[1] != a.port:
        print(f"port {a.port} is in use, using {server.server_address[1]}")
    url = f"http://127.0.0.1:{server.server_address[1]}/?t={token}"
    print(f"SiCode {__version__} in the browser: {url}\nworkspace {os.path.realpath(a.dir)}; Ctrl+C here stops it")
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        web.sim_stop_all()
        if web.engine:
            web.engine.close()
