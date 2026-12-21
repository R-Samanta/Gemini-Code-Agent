import gc
import json
import logging
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import docx
import pymupdf4llm
from google import genai
from google.genai import types

from prompt_toolkit import prompt
from prompt_toolkit.history import InMemoryHistory
history = InMemoryHistory()

# Suppress noisy Mem0/NLP warnings and Qdrant interpreter-shutdown ImportError
logging.getLogger("mem0").setLevel(logging.ERROR)
os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("POSTHOG_DISABLED", "true")

MEMORY_ROOT = Path("/workspace/agent_codes/.mem0")
MEMORY_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["MEM0_DIR"] = str(MEMORY_ROOT)

from mem0 import Memory  # noqa: E402

_ORIG_UNRAISABLEHOOK = sys.unraisablehook


def _quiet_shutdown_hook(unraisable) -> None:
    if (
        unraisable.exc_type is ImportError
        and "sys.meta_path is None" in str(unraisable.exc_value)
    ):
        return
    _ORIG_UNRAISABLEHOOK(unraisable)


sys.unraisablehook = _quiet_shutdown_hook

MODEL = "gemini-3.1-flash-lite"
USER_ID = "agent_user"
MAX_STEPS = 15
MAX_LIST_LINES = 200

WORKSPACE = Path("/workspace").resolve()
LOG_DIR = WORKSPACE / ".proc_logs"
IGNORED_PARTS = {".proc_logs", "__pycache__", ".cache", ".local", ".mem0"}
PROCESSES: dict[int, dict] = {}


def _safe_path(filename: str) -> Path:
    target = (WORKSPACE / filename).resolve()
    if target != WORKSPACE and WORKSPACE not in target.parents:
        raise ValueError(f"Path '{filename}' escapes /workspace.")
    return target


# --- Filesystem Tools ---

def list_files(subdir: str = ".") -> str:
    """Lists files and directories inside /workspace (or a relative subdirectory)."""
    try:
        root = _safe_path(subdir)
        if not root.is_dir():
            return f"Error: '{subdir}' is not a directory."

        lines = []
        truncated = False
        for path in sorted(root.rglob("*")):
            if any(part in IGNORED_PARTS for part in path.parts):
                continue
            rel = path.relative_to(WORKSPACE)
            if path.is_dir():
                lines.append(f"{rel}/")
            else:
                lines.append(f"{rel} ({path.stat().st_size} bytes)")
            if len(lines) >= MAX_LIST_LINES:
                truncated = True
                break

        if not lines:
            return "(workspace is empty)"
        if truncated:
            lines.append(f"... (truncated at {MAX_LIST_LINES} entries; pass a narrower subdir)")
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def read_file(filename: str) -> str:
    """Reads and returns the contents of a file inside /workspace."""
    try:
        target = _safe_path(filename)
        if not target.is_file():
            return f"Error: '{filename}' does not exist."
        return target.read_text(encoding="utf-8")
    except Exception as e:
        return f"Error: {e}"


def write_file(filename: str, content: str) -> str:
    """Creates or overwrites a file inside /workspace (creating parent directories if needed)."""
    try:
        target = _safe_path(filename)
        if target == WORKSPACE:
            return "Error: Cannot overwrite /workspace directory itself."
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {filename}"
    except Exception as e:
        return f"Error: {e}"


def edit_file(filename: str, old_text: str, new_text: str) -> str:
    """Replaces an exact text snippet inside an existing file in /workspace."""
    try:
        target = _safe_path(filename)
        if not target.is_file():
            return f"Error: '{filename}' does not exist."
        content = target.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count == 0:
            return f"Error: Exact target text not found in '{filename}'."
        if count > 1:
            return f"Error: Target text matches {count} times in '{filename}'; provide more surrounding context."
        updated = content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        return f"Updated '{filename}' ({len(updated)} bytes total)."
    except Exception as e:
        return f"Error: {e}"


def delete_file(filename: str) -> str:
    """Deletes a file inside /workspace."""
    try:
        target = _safe_path(filename)
        if not target.is_file():
            return f"Error: '{filename}' does not exist or is not a file."
        target.unlink()
        return f"Deleted '{filename}'."
    except Exception as e:
        return f"Error: {e}"


# --- Execution & Process Management Tools ---

def run_python(filename: str) -> str:
    """Executes a short-lived Python script inside /workspace and returns exit code, stdout, and stderr."""
    try:
        target = _safe_path(filename)
        if not target.is_file():
            return f"Error: '{filename}' does not exist."
        proc = subprocess.run(
            [sys.executable, str(target)],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=15,
        )
        return json.dumps({
            "returncode": proc.returncode,
            "stdout": proc.stdout[-4000:],
            "stderr": proc.stderr[-4000:],
        })
    except subprocess.TimeoutExpired:
        return "Error: Script timed out after 15s. For long-running servers, use spawn_process instead."
    except Exception as e:
        return f"Error: {e}"


def spawn_process(command: str, wait_seconds: float = 0.5) -> str:
    """Starts any shell/CLI command in the background inside /workspace without blocking."""
    LOG_DIR.mkdir(exist_ok=True)
    args = shlex.split(command)
    if not args:
        return "Error: Empty command."

    stamp = int(time.time() * 1000)
    out_path = LOG_DIR / f"{stamp}.out.log"
    err_path = LOG_DIR / f"{stamp}.err.log"
    out_f = out_path.open("w", encoding="utf-8")
    err_f = err_path.open("w", encoding="utf-8")

    try:
        proc = subprocess.Popen(
            args,
            cwd=str(WORKSPACE),
            stdout=out_f,
            stderr=err_f,
            text=True,
            start_new_session=True,
        )
    except Exception as e:
        out_f.close()
        err_f.close()
        return f"Error starting process: {e}"

    PROCESSES[proc.pid] = {
        "proc": proc,
        "command": command,
        "out_path": out_path,
        "err_path": err_path,
        "out_f": out_f,
        "err_f": err_f,
    }

    time.sleep(min(max(wait_seconds, 0.1), 3.0))
    status = "running" if proc.poll() is None else f"exited ({proc.returncode})"

    return json.dumps({
        "pid": proc.pid,
        "status": status,
        "stdout": out_path.read_text(encoding="utf-8")[-2000:],
        "stderr": err_path.read_text(encoding="utf-8")[-2000:],
    })


def check_process(pid: int) -> str:
    """Checks if a spawned process is still running and returns its latest output."""
    entry = PROCESSES.get(pid)
    if not entry:
        return f"Error: Unknown PID {pid}."

    proc = entry["proc"]
    code = proc.poll()
    return json.dumps({
        "pid": pid,
        "status": "running" if code is None else f"exited ({code})",
        "stdout": entry["out_path"].read_text(encoding="utf-8")[-2000:],
        "stderr": entry["err_path"].read_text(encoding="utf-8")[-2000:],
    })


def stop_process(pid: int) -> str:
    """Terminates a running background process by PID."""
    entry = PROCESSES.get(pid)
    if not entry:
        return f"Error: Unknown PID {pid}."

    proc = entry["proc"]
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()

    entry["out_f"].close()
    entry["err_f"].close()
    PROCESSES.pop(pid, None)
    return f"Stopped PID {pid} (exit code {proc.returncode})."


def cleanup_all_processes() -> None:
    for pid in list(PROCESSES):
        print(f"[cleanup] {stop_process(pid)}")


# --- Custom Tools ---

def read_document(filename: str) -> str:
    """Extract readable Markdown/text from a PDF or DOCX file in /workspace."""
    target = _safe_path(filename)
    if not target.exists():
        return f"Error: {filename} not found."

    ext = target.suffix.lower()

    if ext == ".pdf":
        return pymupdf4llm.to_markdown(str(target))

    if ext == ".docx":
        document = docx.Document(str(target))
        parts = []
        for para in document.paragraphs:
            if para.text.strip():
                parts.append(para.text)
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(parts)

    return f"Unsupported format: {ext}. Supported: .pdf, .docx"


# --- Memory Lifecycle & Bound Tools ---

def init_memory() -> Memory:
    mem_config = {
        "llm": {
            "provider": "gemini",
            "config": {
                "model": MODEL,
                "temperature": 0.1,
            },
        },
        "embedder": {
            "provider": "gemini",
            "config": {
                "model": "models/gemini-embedding-001",
                "embedding_dims": 768,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "coding_agent",
                "path": str(MEMORY_ROOT / "qdrant"),
                "embedding_model_dims": 768,
            },
        },
    }
    return Memory.from_config(mem_config)


def close_memory(mem: Memory | None) -> None:
    if mem is None:
        return
    vs = getattr(mem, "vector_store", None)
    if vs is not None:
        for attr in ("client", "_client", "qdrant_client"):
            client = getattr(vs, attr, None)
            if client is not None and hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    pass


def memory_tools(mem: Memory) -> None:
    def search_memory(query: str) -> str:
        hits = mem.search(query=query, filters={"user_id": USER_ID}, top_k=5)
        results = hits.get("results", []) if isinstance(hits, dict) else hits
        bullets = [f"- {item['memory']}" for item in results if item.get("memory")]
        return "\n".join(bullets) if bullets else "No relevant memories found."

    def save_memory(fact: str) -> str:
        mem.add(fact, user_id=USER_ID)
        return f"Saved memory: {fact}"

    TOOL_DISPATCH["search_memory"] = search_memory
    TOOL_DISPATCH["save_memory"] = save_memory


# --- Tool Schemas & Dispatch ---

TOOLS = [
    {
        "type": "function",
        "name": "search_memory",
        "description": (
            "Searches cross-session user memory for stored facts, preferences, identity, "
            "or past project context. Call ONLY when the user's request depends on personal "
            "context, preferences, or prior sessions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Semantic search query for user memories"},
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "save_memory",
        "description": (
            "Saves a concise, durable user fact, preference, or project detail into "
            "cross-session memory when the user explicitly shares or asks to remember it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "fact": {"type": "string", "description": "Clear standalone fact to remember"},
            },
            "required": ["fact"],
        },
    },
    {
        "type": "function",
        "name": "list_files",
        "description": "Lists files and directories inside /workspace or a given relative subdirectory.",
        "parameters": {
            "type": "object",
            "properties": {
                "subdir": {"type": "string", "description": "Relative subdirectory (defaults to '.')"},
            },
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Reads the full contents of an existing file inside /workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Relative file path inside /workspace"},
            },
            "required": ["filename"],
        },
    },
    {
        "type": "function",
        "name": "write_file",
        "description": "Creates or overwrites a file inside /workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Relative file path, e.g. app/server.py"},
                "content": {"type": "string", "description": "Full file contents"},
            },
            "required": ["filename", "content"],
        },
    },
    {
        "type": "function",
        "name": "edit_file",
        "description": "Replaces an exact, unique text block in an existing file inside /workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Relative file path to modify"},
                "old_text": {"type": "string", "description": "Exact existing text to replace"},
                "new_text": {"type": "string", "description": "Replacement text"},
            },
            "required": ["filename", "old_text", "new_text"],
        },
    },
    {
        "type": "function",
        "name": "delete_file",
        "description": "Deletes a file inside /workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Relative file path to delete"},
            },
            "required": ["filename"],
        },
    },
    {
        "type": "function",
        "name": "run_python",
        "description": "Runs a short-lived Python script inside /workspace and returns its exit code, stdout, and stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Relative Python file inside /workspace"},
            },
            "required": ["filename"],
        },
    },
    {
        "type": "function",
        "name": "spawn_process",
        "description": (
            "Starts any command (such as 'python -u server.py', tests, or shell commands) "
            "inside /workspace without blocking. Returns PID, status, and initial stdout/stderr."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command to run in /workspace, e.g. 'python -u server.py'"},
                "wait_seconds": {"type": "number", "description": "Seconds to wait before reading initial logs (default 0.5)"},
            },
            "required": ["command"],
        },
    },
    {
        "type": "function",
        "name": "check_process",
        "description": "Checks whether a spawned PID is still running and reads its latest stdout/stderr logs.",
        "parameters": {
            "type": "object",
            "properties": {
                "pid": {"type": "integer", "description": "Process ID returned by spawn_process"},
            },
            "required": ["pid"],
        },
    },
    {
        "type": "function",
        "name": "stop_process",
        "description": "Stops a running background process by PID.",
        "parameters": {
            "type": "object",
            "properties": {
                "pid": {"type": "integer", "description": "Process ID to terminate"},
            },
            "required": ["pid"],
        },
    },
    {
        "type": "function",
        "name": "read_document",
        "description": "Extract readable Markdown/text from a PDF (.pdf) or Word (.docx) document inside /workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Relative path to the .pdf or .docx file inside /workspace (e.g. 'resume.pdf' or 'agent_codes/notes.docx').",
                }
            },
            "required": ["filename"],
        },
    },
]

TOOL_DISPATCH = {
    "list_files": list_files,
    "read_file": read_file,
    "write_file": write_file,
    "edit_file": edit_file,
    "delete_file": delete_file,
    "run_python": run_python,
    "spawn_process": spawn_process,
    "check_process": check_process,
    "stop_process": stop_process,
    "read_document": read_document,
}

SYSTEM_INSTRUCTION = (
    "You are an autonomous coding agent working inside /workspace. "
    "Use search_memory before starting or resuming project work to recall existing project paths, "
    "architecture decisions, environment constraints, and past debugging lessons. "
    "Use save_memory whenever you build, modify, start/configure, or debug a project, make an architectural choice, or solve a non-obvious bug—"
    "recording concise engineering facts (project folder, file roles, entrypoints, ports, dependencies, and gotchas), never raw source code. "
    "Prompt the user to keep persistent project code in /workspace/agent_codes. "
    "Stay strictly within the scope of the user's request; do not re-run data pipelines or unrelated scripts unless asked. "
    "Inspect files with list_files, read_file, or read_document when needed, and read existing files before editing. "
    "Use run_python only for fast local scripts (<15s); use spawn_process and check_process for installs, network calls, and background services. "
    "Never repeat an identical failing or no-op command—if a command times out, lacks a system utility, or returns the same output twice, "
    "diagnose the root cause and switch strategy (using Python standard library or built-in process tools instead of external OS binaries). "
    "For servers, bind to 0.0.0.0, ensure entrypoints are directly runnable, manage tracked processes via stop_process, "
    "and verify a live HTTP response before reporting success."
    "write python scripts whenever necessary to accomplish the user's request"
    "ask the user for clarification if the request is ambiguous or incomplete"
)


def run_turn(client: genai.Client, model: str, user_input: str, prev_id: str | None) -> str:
    """Sends a user message, executes any requested tool calls in a loop, and returns the latest interaction ID."""
    kwargs = {
        "model": model,
        "input": user_input,
        "tools": TOOLS,
        "system_instruction": SYSTEM_INSTRUCTION,
    }
    if prev_id:
        kwargs["previous_interaction_id"] = prev_id

    interaction = client.interactions.create(**kwargs)
    recent_calls: list[tuple[str, str]] = []
    output_text = interaction.output_text or ""

    for step_idx in range(MAX_STEPS):
        fc_steps = [s for s in (interaction.steps or []) if s.type == "function_call"]
        if not fc_steps:
            output_text = interaction.output_text or ""
            break

        tool_results = []
        loop_tripped = False

        for step in fc_steps:
            fn = TOOL_DISPATCH.get(step.name)
            args = step.arguments or {}
            sig = (step.name, json.dumps(args, sort_keys=True, default=str))
            recent_calls.append(sig)

            if len(recent_calls) >= 3 and recent_calls[-3:] == [sig, sig, sig]:
                output_text = (
                    f"Stopped after repeating `{step.name}` 3 times with identical arguments. "
                    "Inspect the logs or adjust the command before retrying."
                )
                loop_tripped = True
                break

            try:
                res = fn(**args) if fn else f"Error: Unknown tool '{step.name}'"
            except Exception as e:
                res = f"Error executing {step.name}: {e}"

            preview = str(res).replace("\n", " ")[:120]
            print(f"  [tool] {step.name}({args}) -> {preview}", flush=True)
            tool_results.append({
                "type": "function_result",
                "name": step.name,
                "call_id": step.id,
                "result": [{"type": "text", "text": str(res)}],
            })

        if loop_tripped:
            break

        interaction = client.interactions.create(
            model=model,
            input=tool_results,
            tools=TOOLS,
            system_instruction=SYSTEM_INSTRUCTION,
            previous_interaction_id=interaction.id,
        )
        output_text = interaction.output_text or ""
    else:
        output_text = (
            output_text
            or f"Stopped after reaching {MAX_STEPS} tool steps without a final response."
        )

    print(f"\nAgent > {output_text}\n")
    return interaction.id


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.")
        sys.exit(1)

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=120_000),
    )
    memory: Memory | None = init_memory()
    memory_tools(memory)
    last_interaction_id: str | None = None

    print("Gemini Interactive Coding Agent (/workspace)")
    print("Commands: /procs, /mem, /forget, /clear, /exit\n")

    try:
        while True:
            try:
                user_prompt = prompt("You > ", history=history)
            except (KeyboardInterrupt, EOFError):
                break

            if not user_prompt:
                continue
            if user_prompt.lower() in {"/exit", "exit", "quit"}:
                break
            if user_prompt.lower() == "/clear":
                last_interaction_id = None
                print("[session] Conversation history cleared.\n")
                continue
            if user_prompt.lower() == "/mem":
                all_mems = memory.get_all(filters={"user_id": USER_ID})
                items = all_mems.get("results", []) if isinstance(all_mems, dict) else all_mems
                if not items:
                    print("[memory] No saved memories yet.\n")
                else:
                    for item in items:
                        print(f"  - {item.get('memory')}")
                    print()
                continue
            if user_prompt.lower() == "/forget":
                memory.delete_all(user_id=USER_ID)
                print("[memory] All cross-session memories deleted.\n")
                continue
            if user_prompt.lower() == "/procs":
                if not PROCESSES:
                    print("[procs] No active tracked processes.\n")
                else:
                    for pid, info in PROCESSES.items():
                        state = "running" if info["proc"].poll() is None else f"exited ({info['proc'].returncode})"
                        print(f"  PID {pid}: {info['command']} [{state}]")
                    print()
                continue

            try:
                last_interaction_id = run_turn(client, MODEL, user_prompt, last_interaction_id)
            except Exception as e:
                print(f"\n[API Error] {e}\n")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        cleanup_all_processes()
        TOOL_DISPATCH.pop("search_memory", None)
        TOOL_DISPATCH.pop("save_memory", None)
        close_memory(memory)
        memory = None
        gc.collect()


if __name__ == "__main__":
    main()