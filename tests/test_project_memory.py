import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sicode import orbit
from sicode.cli import App
from sicode.web import Task, Web


class ProjectMemoryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        home = patch.object(Path, "home", return_value=root)
        home.start()
        self.addCleanup(home.stop)
        self.memory = orbit.ProjectMemory(root)

    def test_watch_across_restarts(self):
        self.memory.command("goal Compare engines")
        file = self.memory.root / "review notes.md"
        file.write_text("a")
        self.memory.command("watch 1 review notes.md")
        reopened = orbit.ProjectMemory(self.memory.root)
        self.assertFalse(reopened.entries(check_files=True)[0]["changed"])
        file.write_text("b")
        self.assertTrue(reopened.entries(check_files=True)[0]["changed"])
        reopened.command("reviewed 1")
        self.assertFalse(reopened.entries(check_files=True)[0]["changed"])
        file.unlink()
        self.assertTrue(reopened.entries(check_files=True)[0]["changed"])
        reopened.command("watch 1 off")
        entry = reopened.entries(check_files=True)[0]
        self.assertIsNone(entry["file"])
        self.assertFalse(entry["changed"])
        with self.assertRaises(ValueError):
            reopened.command("watch 1 ../outside")
        reopened.command("done 1")
        self.assertEqual(reopened.with_context("hello"), "hello")

    def test_concurrent_writes_and_isolation(self):
        other = orbit.ProjectMemory(self.memory.root / "other")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.memory.command, [f"remember preference {n}" for n in range(12)]))
        self.assertEqual(len(self.memory.entries()), 12)
        self.assertEqual(other.entries(), [])
        with self.assertRaises(ValueError):
            other.command("forget 1")
        self.assertIn("preference 11", self.memory.with_context("request"))

    def test_due_dates_survive_reopen_and_clear_on_completion(self):
        self.memory.command("goal Check throughput")
        self.memory.command("remind 1 2000-01-01")
        self.assertTrue(orbit.ProjectMemory(self.memory.root).entries()[0]["due"])
        self.memory.command("remind 1 2099-12-10")
        self.assertFalse(self.memory.entries()[0]["due"])
        self.memory.command("remind 1 off")
        self.assertIsNone(self.memory.entries()[0]["day"])
        self.memory.command("remind 1 2000-01-01")
        self.memory.command("done 1")
        with self.memory.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM reminders").fetchone()[0], 0)

    def make_web(self):
        args = SimpleNamespace(mode="ask", planner="api", worker_effort="low", worker_model="local")
        task_dir = patch("sicode.web.TASKS_DIR", str(self.memory.root / "tasks"))
        task_dir.start()
        self.addCleanup(task_dir.stop)
        with patch("sicode.web.load_config", return_value={}), patch("sicode.web.RuntimeRouterML"):
            web = Web(args)
        web.push_state = Mock()
        web.ml.observe.return_value = (0, None)
        web.project_cloud_ratio[str(self.memory.root)] = 100
        web.tasks["t"] = Task(str(self.memory.root), "t")
        return web

    def test_legacy_task_stays_local_after_rename(self):
        web = self.make_web()
        web.tasks["t"].save()
        path = self.memory.root / "tasks/t.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        del data["orbit_mode"]
        for field in ("beacon_mode", "muse_mode"):
            with self.subTest(field=field):
                path.write_text(json.dumps({**data, field: True}), encoding="utf-8")
                reopened = Task.load(path)
                self.assertTrue(reopened.orbit_mode)
                reopened.save()
                self.assertTrue(json.loads(path.read_text(encoding="utf-8"))["orbit_mode"])

    def test_model_load_progress_from_background_thread(self):
        web = self.make_web()
        web.a.exe, web.a.backend, web.a.vram_cap = "qwen", "vulkan", 0
        task = web.tasks["t"]
        web._ctx.run = {"task": task, "sub": False, "by": ""}

        def load(*args, on_progress, **kwargs):
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(on_progress, 0.5, "allocating expert cache").result()
            self.assertEqual(task.items[0]["progress"], 0.5)
            self.assertIn("allocating expert cache", task.items[0]["text"])
            return SimpleNamespace(ctx=8192)

        with patch("sicode.web.Engine", side_effect=load) as engine:
            web.start_engine()
        engine.call_args.kwargs["on_progress"](0.9, "late update")
        self.assertEqual(task.items[0]["progress"], 1.0)
        self.assertEqual(task.items[0]["status"], "done")

    def test_web_routes_share_memory_and_start_local_goal(self):
        web = self.make_web()
        task = web.tasks["t"]
        result = web.api("/api/send", {}, {"task": "t", "text": "Project goal: Profile review"})
        self.assertIn("Saved goal", result["orbit_message"])
        self.assertEqual(self.memory.entries()[0]["text"], "Profile review")
        with patch.object(web, "_start_work", return_value=True) as start:
            web.api("/api/orbit", {}, {"task": "t", "command": "run 1"})
            start.assert_called_once_with(task, "Work on this saved goal: Profile review", "local")
        self.assertEqual(web.api("/api/orbit", {"task": "t"}, {})["entries"], self.memory.entries())
        self.assertTrue(Task.load(self.memory.root / "tasks/t.json").orbit_mode)

    def test_web_orbit_overrides_routes_and_skips_cloud_monitor(self):
        web = self.make_web()
        task = web.tasks["t"]
        web.api("/api/orbit", {}, {"task": "t", "command": "remember Private context"})
        web.start_engine = Mock()
        web._active_planner = Mock(side_effect=AssertionError("unexpected cloud route"))
        stats = {"steps": 1, "gen_tokens": 1, "gen_s": 1}
        with patch("sicode.web.run_task", return_value=("ok", stats)) as run, patch("sicode.web.threading.Thread") as thread:
            web.work(task, "follow up", "hybrid")
            thread.assert_not_called()
            self.assertIn("Private context", run.call_args.args[2])
            self.assertEqual(task.items[0]["route"], "local")
            web.api("/api/restart", {}, {"task": "t", "route": "cloud"})
            self.assertEqual(thread.call_args.kwargs["args"][2], "local")
        web._active_planner.assert_not_called()
        self.assertIn("error", web.api("/api/send", {}, {"task": "t", "text": "read", "media": [{"name": "a.jpg"}]}))

    def test_ordinary_web_chats_omit_saved_context(self):
        web = self.make_web()
        self.memory.command("remember Private context")
        web._active_planner = Mock(return_value=("codex", "low"))
        web.login_turn = Mock()
        for route in ("hybrid", "cloud"):
            web.work(web.tasks["t"], "ordinary", route)
            self.assertEqual(web.login_turn.call_args.args[0], "ordinary")
            self.assertNotIn("Private context", web.login_turn.call_args.kwargs["prior"])

    def test_terminal_orbit_overrides_tags_and_cloud_share(self):
        args = SimpleNamespace(mode="ask", dir=str(self.memory.root), planner="api", cloud=100)
        with patch("sicode.cli.load_config", return_value={}):
            app = App(args)
        app.local_turn, app.claude_turn = Mock(), Mock()
        app.turn("Project goal: Measure memory")
        app.command("/orbit run 1")
        for request in ("next", "[c] next", "[m] next"):
            app.turn(request)
            self.assertIn("Measure memory", app.local_turn.call_args.args[0])
        app.pending_media.append({"path": "image.jpg"})
        app.turn("inspect")
        self.assertEqual(app.local_turn.call_count, 4)
        app.claude_turn.assert_not_called()
        app.command("/orbit off")
        app.turn("ordinary")
        self.assertEqual(app.claude_turn.call_args.args[0], "ordinary")
