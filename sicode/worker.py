"""The local model: Qwen3.8-Flash-Next in qwen.exe --pipe, running its own tool loop."""
import json
import os
import re
import subprocess
import tempfile
import threading
import time

from . import sysinfo
from .tools import TOOLS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME_MODELS = os.path.join(os.path.expanduser("~"), ".sicode", "models")  # where `sicode --download-model` puts it
MODEL_REPO, MODEL_DIR, MODEL_QUANT = "unsloth/Qwen3.8-Flash-Next-GGUF", "Qwen3.8-Flash-Next-GGUF", "UD-Q4_K_XL"
DS41_REPO, DS41_DIR, DS41_QUANT = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "DeepSeek-V4.1-Flash-1214-GGUF", "UD-Q4_K_XL"
EXTRA_MODEL_DIRS = [d for d in (os.environ.get("SICODE_MODELS_DIR"), r"E:\models" if os.name == "nt" else None) if d]


def _first(paths):
    return next((p for p in paths if os.path.exists(p)), paths[-1])


_EXE_NAME = "qwen.exe" if os.name == "nt" else "qwen"
# The engine: SICODE_ENGINE, a build in a checkout of the repository, or the one shipped inside the wheel.
DEFAULT_EXE = os.environ.get("SICODE_ENGINE") or _first([
    os.path.join(REPO, "build", "Release", _EXE_NAME),
    os.path.join(REPO, "build", _EXE_NAME),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", _EXE_NAME)])
# The model: SICODE_MODEL, the checkout's models folder, or the download folder in the user's home.
DEFAULT_MODEL = os.environ.get("SICODE_MODEL") or _first([
    os.path.join(REPO, "models", MODEL_DIR, MODEL_QUANT),
    os.path.join(HOME_MODELS, MODEL_DIR, MODEL_QUANT)])


def local_models(also=()):
    """The model folders found next to the engine's checkout and in ~/.sicode/models: [{path, label}].

    A GGUF quantisation is a folder of .gguf files (models/<name>/<quant>); an FP8 model is a folder named *-FP8
    with safetensors. The 4-bit Flash-Next, the default, comes first.
    """
    found = {}
    for base in (os.path.join(REPO, "models"), HOME_MODELS, *EXTRA_MODEL_DIRS):
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            d = os.path.join(base, name)
            if not os.path.isdir(d):
                continue
            try:
                for sub in sorted(os.listdir(d)):
                    q = os.path.join(d, sub)
                    if not os.path.isdir(q):
                        continue
                    ggufs = [f for f in os.listdir(q) if f.endswith(".gguf")]
                    # a folder holding only a draft head (Qwen4-35B-A3B's MTP/) is not a model
                    if ggufs and not all(f.startswith("mtp-") for f in ggufs):
                        kind = f"4-bit, {sub}" if sub.upper().startswith(("UD-Q4", "Q4")) else f"{sub}, GGUF"
                        found.setdefault(os.path.normcase(q), {"path": q, "label": f"{name.removesuffix('-GGUF')} ({kind})"})
                if name.upper().endswith("-FP8") and any(f.endswith(".safetensors") for f in os.listdir(d)):
                    found.setdefault(os.path.normcase(d), {"path": d, "label": f"{name.removesuffix('-FP8')} (FP8)"})
            except OSError:
                continue
    for extra in also:  # a model chosen by path, outside the two folders
        if extra and os.path.exists(extra) and os.path.normcase(extra) not in found:
            parent = os.path.basename(os.path.dirname(extra))
            found[os.path.normcase(extra)] = {"path": extra, "label": f"{parent}/{os.path.basename(extra)}"}
    out = list(found.values())
    key = os.path.normcase(DEFAULT_MODEL)
    if os.path.exists(DEFAULT_MODEL) and key not in found:
        out.append({"path": DEFAULT_MODEL, "label": os.path.basename(os.path.dirname(DEFAULT_MODEL)) or DEFAULT_MODEL})
    for m in out:
        m["default"] = os.path.normcase(m["path"]) == key
    out.sort(key=lambda m: (not m["default"], m["label"].lower()))
    return out


def download_model(dst=None):
    """Downloads Qwen3.8-Flash-Next UD-Q4_K_XL (about 111 GB) and its draft head (4 GB) from Hugging Face.

    Re-running resumes and skips files that are already complete. Returns the model folder.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "huggingface_hub"])
        from huggingface_hub import snapshot_download
    dst = dst or os.path.join(HOME_MODELS, MODEL_DIR)
    print(f"{MODEL_REPO} {MODEL_QUANT} -> {dst}")
    snapshot_download(repo_id=MODEL_REPO, local_dir=dst, allow_patterns=[MODEL_QUANT + "/*", "mtp-*.gguf"], max_workers=8)
    return os.path.join(dst, MODEL_QUANT)


def download_deepseek(dst=None, quant=DS41_QUANT):
    """Downloads DeepSeek-V4.1-Flash-1214 UD-Q4_K_XL (506.9 GB, 9 GGUF shards) from Hugging Face.

    Defaults to E:\\models\\DeepSeek-V4.1-Flash-1214-GGUF on Windows when E:\\ exists (otherwise
    ~/.sicode/models/DeepSeek-V4.1-Flash-1214-GGUF). Re-running resumes cleanly.
    """
    import shutil
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "huggingface_hub"])
        from huggingface_hub import snapshot_download
    if not dst:
        base = r"E:\models" if (os.name == "nt" and os.path.exists("E:\\")) else HOME_MODELS
        dst = os.path.join(base, DS41_DIR)
    os.makedirs(dst, exist_ok=True)
    free_gb = shutil.disk_usage(dst).free / (1024 ** 3)
    if free_gb < 520:
        print(f"Warning: {dst} has {free_gb:.1f} GB free; {quant} requires ~507 GB (plus ~10 GB headroom).")
    # Keep hub/Xet caches on the destination drive without overriding HF_HOME (so ~/.cache/huggingface/token
    # stays active). Shard 8 (209 GB Engram table) exceeds HF's 50 GB plain-HTTP limit and requires hf_xet;
    # max_workers=1 downloads one shard at a time cleanly without 8-way Xet contention.
    cache_dir = os.path.join(os.path.dirname(dst), ".hf_cache")
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.pop("HF_HUB_DISABLE_XET", None)
    os.environ.setdefault("HF_XET_CACHE", os.path.join(cache_dir, "xet"))
    os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "16")
    print(f"{DS41_REPO} {quant} -> {dst} ({free_gb:.1f} GB free)")
    snapshot_download(repo_id=DS41_REPO, local_dir=dst, cache_dir=cache_dir, allow_patterns=[quant + "/*"], max_workers=1)
    return os.path.join(dst, quant)

# The system block the model's chat template (tokenizer.chat_template in the GGUF) renders for tool use.
EFFORT = {
    "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
             "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
    "medium": "",
    "low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
           "without unnecessary elaboration.",
}
TOOL_FORMAT = """

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""

# For a task delegated by Claude: the reply without a tool call is a report to someone who saw none of the work.
WORKER_PROMPT = """You are a software engineer working in the repository at the workspace root. You receive one task \
from the lead engineer and carry it out yourself with the tools: read the relevant files before changing them, make \
the changes, and check your work (build or run the tests when the task or the repository gives you a way to).

Stay inside the task: do not refactor or fix things you were not asked about; mention them in the report instead.

When the task is done, or you cannot finish it, reply without a tool call. That reply is your report to the lead \
engineer, who has not seen your work: say what you changed (files and functions), what you ran and its result, and \
anything that is unfinished or that you are unsure about."""

# For a request typed by the user: an interactive coding assistant in their terminal.
DIRECT_PROMPT = """You are SiCode, a coding assistant working in the user's terminal, in the repository at the \
workspace root. The user types requests and you carry them out yourself with the tools.

- Answer a question that needs no look at the repository directly. Otherwise read the relevant files before you \
answer or change anything; do not guess at code you have not read.
- Make the changes the request asks for and no others. Check your work when there is a way to (build, run the tests).
- For a job with several steps, call update_plan first and again as steps finish.
- The user sees each tool call and each file change as it happens, and may decline one; if they do, do not retry \
it, ask what they want instead.
- A reply without a tool call ends your turn. Keep it short, since it is read in a terminal: what you did or found, \
what you ran and its result, and anything unfinished. No headings for a short answer."""


# Qwen4's chat template renders the tool list itself, in its own words, after "Reasoning effort is set to ...".
QWEN4_TOOLS = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
               "function signatures within <tools></tools> XML tags:\n<tools>\n{lines}\n</tools>\n\nIf you choose to call "
               "a function, use exactly this format:\n<tool_call>\n<function={{function-name}}>\n<parameter={{parameter-name}}>"
               "\n{{parameter-value}}\n</parameter>\n</function>\n</tool_call>")
QWEN4_EFFORT = {"xhigh": "xhigh", "medium": "high", "low": "low"}

DS41_TOOLS = (
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing "
    "a \"<｜DSML｜ calls>\" block like the following:\n\n"
    "<｜DSML｜ calls>\n"
    "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
    "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
    "...\n"
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>\n\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, "
    "arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
    "### Available Tool Schemas\n\n{lines}\n\n"
    "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls."
)


def ds41_request(effort, prompt, instructions=""):
    """First-turn request fields for DeepSeek-V4.1-Flash (native DSML tool calling)."""
    system = prompt
    if instructions:
        system += "\n\n# Project instructions\n\nThe repository's own notes for assistants:\n\n" + instructions
    schemas = [json.dumps({"name": t["name"], "description": t["description"], "parameters": t["input_schema"]})
               for t in TOOLS]
    return {"system": system, "tools": DS41_TOOLS.format(lines="\n".join(schemas)),
            "effort": QWEN4_EFFORT.get(effort, "high")}


def tool_lines():
    return [json.dumps({"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                         "parameters": t["input_schema"]}}) for t in TOOLS]


def qwen4_request(effort, prompt, instructions=""):
    """The first request's fields for a model with the Qwen4 chat format: the engine puts the effort and the tool
    list into the template's own system turn and `system` into a second one."""
    system = prompt
    if instructions:
        system += "\n\n# Project instructions\n\nThe repository's own notes for assistants:\n\n" + instructions
    return {"system": system, "tools": QWEN4_TOOLS.format(lines="\n".join(tool_lines())),
            "effort": QWEN4_EFFORT.get(effort, "high")}


def system_prompt(effort, prompt, instructions=""):
    lines = tool_lines()
    head = EFFORT[effort] + "\n\n" if EFFORT[effort] else ""
    text = head + "# Tools\n\nYou have access to the following functions:\n\n<tools>\n" + "\n".join(lines) + \
        "\n</tools>" + TOOL_FORMAT + "\n\n" + prompt
    if instructions:
        text += "\n\n# Project instructions\n\nThe repository's own notes for assistants:\n\n" + instructions
    return text


CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*(?:</tool_call>|$)", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
DSML_CALL_RE = re.compile(r"<｜DSML｜\s*invoke\s+name=\"([^\"]+)\">(.*?)</｜DSML｜\s*invoke>", re.S)
DSML_PARAM_RE = re.compile(r"<｜DSML｜\s*parameter\s+name=\"([^\"]+)\"\s+string=\"(true|false)\">(.*?)</｜DSML｜\s*parameter>", re.S)
SCHEMAS = {t["name"]: t["input_schema"]["properties"] for t in TOOLS}


def parse_reply(text):
    """Splits a raw reply into (reasoning, answer text, [(tool name, args)])."""
    think, sep, rest = text.rpartition("</think>")
    if not sep:
        think, rest = "", text
    calls = []
    for name, body in CALL_RE.findall(rest):
        name = name.strip()
        args = {}
        for key, value in PARAM_RE.findall(body):
            key = key.strip()
            if SCHEMAS.get(name, {}).get(key, {}).get("type") == "integer":
                try:
                    value = int(value.strip())
                except ValueError:
                    pass
            args[key] = value
        calls.append((name, args))
    if not calls and "<｜DSML｜" in rest:
        for name, body in DSML_CALL_RE.findall(rest):
            name = name.strip()
            args = {}
            for key, is_str, value in DSML_PARAM_RE.findall(body):
                key = key.strip()
                if is_str == "false":
                    try:
                        value = json.loads(value)
                    except ValueError:
                        pass
                elif SCHEMAS.get(name, {}).get(key, {}).get("type") == "integer":
                    try:
                        value = int(value.strip())
                    except ValueError:
                        pass
                args[key] = value
            calls.append((name, args))
    answer = rest.split("<tool_call>")[0].split("<｜DSML｜")[0].strip()
    return think.strip(), answer, calls


class Engine:
    """qwen.exe --pipe: one JSON request per line in, JSON lines out. The engine holds the conversation."""

    def __init__(self, exe=DEFAULT_EXE, model=DEFAULT_MODEL, backend="vulkan", extra=(), vram_cap_gb=0, ram_cap_gb=0, on_progress=None):
        """vram_cap_gb / ram_cap_gb: most VRAM / physical RAM in use counting other programs (RAM defaults to & caps at 90%)."""
        if not os.path.exists(exe):
            raise RuntimeError(f"{exe} not found: build the engine (setup.bat) or set SICODE_ENGINE")
        if not os.path.exists(model):
            raise RuntimeError(f"the model is not at {model}: run `sicode --download-model` (about 115 GB) "
                               "or set SICODE_MODEL")
        tmp = tempfile.gettempdir()
        self.log_path = os.path.join(tmp, "sicode-engine.log")
        self.stop_path = os.path.join(tmp, f"sicode-stop-{os.getpid()}")  # its existence interrupts generation
        self.log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        # its own process group: Ctrl+C in the console interrupts the assistant, not the loaded model
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0
        env = dict(os.environ)
        self.vram_limit_mb = None
        if vram_cap_gb and vram_cap_gb > 0:
            # the engine is told how much it may take itself: the cap less what other programs hold right now
            now = sysinfo.vram()
            others = (now[0] >> 20) if now else 0
            self.vram_limit_mb = max(0, int(vram_cap_gb * 1024) - others)
            env["QW_VRAM_LIMIT_MB"] = str(self.vram_limit_mb)
        self.ram_cap_mb = None
        ram_now = sysinfo.ram()
        if ram_now and ram_now[1] > 0:
            max_90_mb = (ram_now[1] * 9 // 10) >> 20
            if ram_cap_gb and ram_cap_gb > 0:
                self.ram_cap_mb = min(int(ram_cap_gb * 1024), max_90_mb)
            else:
                self.ram_cap_mb = max_90_mb
            env["QW_RAM_CAP_MB"] = str(self.ram_cap_mb)
        elif ram_cap_gb and ram_cap_gb > 0:
            self.ram_cap_mb = int(ram_cap_gb * 1024)
            env["QW_RAM_CAP_MB"] = str(self.ram_cap_mb)
        self.proc = subprocess.Popen([os.path.abspath(exe), "--pipe", "--model", os.path.abspath(model), "--backend", backend, *extra],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                     creationflags=flags, env=env)
        done = threading.Event()
        if on_progress is not None:
            stages = [
                ("ready in", 0.98, "finalizing"),
                ("touched", 0.90, "warming expert weights in RAM"),
                ("preloaded", 0.70, "preloading hot experts"),
                ("[ds41 3-tier]", 0.75, "initializing 3-tier VRAM+RAM+SSD cache"),
                ("expert cache", 0.50, "allocating expert cache"),
                ("VRAM:", 0.45, "sizing VRAM"),
                ("dense weights", 0.35, "uploading dense weights"),
                ("[vulkan]", 0.15, "initializing GPU"),
                ("[cuda]", 0.15, "initializing GPU"),
                ("[cpu]", 0.25, "loading model on CPU"),
            ]
            def _watch():
                last_pct = 0.0
                while not done.is_set():
                    try:
                        with open(self.log_path, encoding="utf-8", errors="replace") as f:
                            text = f.read()
                        for needle, pct, label in stages:
                            if needle in text and pct > last_pct:
                                last_pct = pct
                                on_progress(pct, label)
                                break
                    except OSError:
                        pass
                    done.wait(0.15)
            threading.Thread(target=_watch, daemon=True).start()
        try:
            ready = self._read()
            self.ctx = ready["ctx"]
            self.chat_format = ready.get("chat_format", "qwen3.8")  # "qwen4": tools and tool results its own way
        finally:
            done.set()
        self.ctx_used = 0
        self.cache = {"hits": 0, "misses": 0, "last": None, "cached": 0, "experts": 0}

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            self.log.flush()
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                tail = f.read()[-1500:]
            raise RuntimeError(f"the engine stopped (exit code {self.proc.wait()}):\n{tail}")
        reply = json.loads(line.decode("utf-8", errors="replace"))
        if "error" in reply:
            raise RuntimeError("engine: " + reply["error"])
        return reply

    def _write(self, obj):
        self.proc.stdin.write(json.dumps(obj).encode("ascii") + b"\n")
        self.proc.stdin.flush()

    def reset(self):
        self._write({"op": "reset"})
        self._read()
        self.ctx_used = 0

    def turn(self, user, system=None, max_tokens=8192, think=True, on_delta=None, tool_results=None, extra=None):
        """Appends a user turn and returns the engine's reply. on_delta(text) receives the reply as it is written.

        tool_results: tool outputs to send before the reply (tool turns in the Qwen4 format, <tool_response> blocks
        otherwise); user may then be None. extra: more request fields (tools, effort).
        Ctrl+C stops the generation: the engine closes the partial reply, then KeyboardInterrupt is raised.
        """
        req = {"max_tokens": max_tokens, "think": think, "stream": True,  # always: the delta lines are also what lets Ctrl+C be noticed
               "interrupt_file": self.stop_path}
        if user is not None:
            req["user"] = user
        if tool_results:
            req["tool_results"] = tool_results
        if system:
            req["system"] = system
        if extra:
            req.update(extra)
        if os.path.exists(self.stop_path):  # left by an interrupt() that came after its reply had ended
            os.remove(self.stop_path)
        self._write(req)
        interrupted = False
        while True:
            # the final reply is always read, also when interrupted: it must not be left in the pipe
            try:
                msg = self._read()
                if "delta" in msg:
                    if on_delta and not interrupted:
                        on_delta(msg["delta"])
                    continue
            except KeyboardInterrupt:  # Ctrl+C, or raised by on_delta
                interrupted = True
                open(self.stop_path, "w").close()
                continue
            break
        self.ctx_used = msg.get("ctx_used", self.ctx_used)
        hits, misses = msg.get("expert_hits", 0), msg.get("expert_misses", 0)
        if hits + misses:  # the VRAM expert cache: lookups it served in this reply, and since the start
            dh, dm = hits - self.cache["hits"], misses - self.cache["misses"]
            self.cache = {"hits": hits, "misses": misses, "last": dh / (dh + dm) if dh + dm else self.cache["last"],
                          "cached": msg.get("experts_cached", 0), "experts": msg.get("experts", 0)}
        if interrupted or msg.get("interrupted"):  # Ctrl+C here, or interrupt() from another thread
            if os.path.exists(self.stop_path):
                os.remove(self.stop_path)
            raise KeyboardInterrupt
        return msg

    def interrupt(self):
        """Stops the reply being generated, from another thread: turn() then raises KeyboardInterrupt there."""
        open(self.stop_path, "w").close()

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()


def run_task(engine, workspace, task, on_event=lambda kind, data: None, effort="low", max_steps=60, fresh=True,
             prompt=WORKER_PROMPT, instructions="", stream=False):
    """Runs one request to completion on the local model. Returns (final reply, stats).

    fresh=False continues the conversation the engine already holds (a follow-up) instead of starting a new one.
    on_event(kind, data) reports progress: ("delta", text) while a reply is written (with stream), ("reply", None)
    when one is complete, ("call", (name, args)), ("result", text), ("stats", engine reply).
    """
    if fresh:
        engine.reset()
    stats = {"steps": 0, "gen_tokens": 0, "prefill_tokens": 0, "ctx_used": 0, "gen_s": 0.0}
    chat_fmt = getattr(engine, "chat_format", "")
    qwen4 = chat_fmt == "qwen4"
    ds41 = chat_fmt == "deepseek41"
    if ds41:
        first = ds41_request(effort, prompt, instructions)
        system, extra = first.pop("system"), first
    elif qwen4:
        first = qwen4_request(effort, prompt, instructions)
        system, extra = first.pop("system"), first
    else:
        system, extra = system_prompt(effort, prompt, instructions), None
    user, tool_results = task, None
    on_delta = (lambda text: on_event("delta", text)) if stream else None
    answer = ""
    for step in range(max_steps):
        start = step == 0 and fresh
        reply = engine.turn(user, system=system if start else None, on_delta=on_delta, tool_results=tool_results,
                            extra=extra if start else None)
        user, tool_results = None, None
        stats["steps"] += 1
        stats["gen_tokens"] += reply["gen_tokens"]
        stats["prefill_tokens"] += reply["prefill_tokens"]
        stats["ctx_used"] = reply["ctx_used"]
        stats["gen_s"] += reply["gen_tokens"] / max(reply["gen_tps"], 1e-9)
        on_event("stats", reply)
        on_event("reply", None)
        _, answer, calls = parse_reply(reply["text"])
        if reply["ctx_used"] > reply["ctx"] - 12000:
            return (answer + "\n\n[stopped: the local model's context is full; the request is not finished]").strip(), stats
        if not calls:
            if not reply["finished"]:  # cut off by the token limit, mid-thought or mid-call
                user = "Your last reply was cut off at the length limit. Continue; write long files in several edits."
                continue
            return answer or "[the local model returned an empty reply]", stats
        results = []
        for name, args in calls:
            on_event("call", (name, args))
            # file contents must not be read as chat-template control tokens
            result = workspace.call(name, args).replace("<|im_", "<| im_").replace("<｜", "< ｜")
            on_event("result", result)
            results.append(result)
        if qwen4 or ds41:
            tool_results = results
        else:
            user = "\n".join(f"<tool_response>\n{r}\n</tool_response>" for r in results)
    return f"[stopped after {max_steps} steps without finishing]\n{answer}", stats
