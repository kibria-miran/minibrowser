import argparse
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

DEFAULT_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_MAX_STEPS = 25
MAX_ALLOWED_STEPS = 100
MAX_OUTPUT_BYTES = 16_384
MAX_HISTORY_CHARS = 24_000
SUBPROCESS_TIMEOUT = 120
MAX_RETRIES = 3

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2
EXIT_MAX_STEPS = 3
EXIT_HARNESS_MISSING = 4
EXIT_TIMEOUT = 5
EXIT_API_ERROR = 6

RETRYABLE_ERRORS = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
)

SYSTEM = """You are a web agent. Each turn reply with ONE ```python block, run by browser-harness (helpers pre-imported:
new_tab(url), goto_url(url), wait_for_load(), page_info(), js(expr) (use 'return ...'), click_at_xy(x,y), type_text(s),
press_key(k), scroll(x,y,dy=600)). Screenshot capture is not available in this wrapper. Always print() what you need. Keep output small.
Never guess selectors: first inspect the real DOM (print a small slice of outerHTML or Array.from(document.querySelectorAll("a")).slice(0,20)). querySelectorAll returns a NodeList, so wrap it in Array.from() before slice or map. Always reply with a python block unless finishing.
When done, reply with plain text starting with FINISH: followed by the full answer written out in full (never say "above"). Reuse the current tab; do not open new tabs for each step."""

_CODE_BLOCK_RE = re.compile(r"```python\r?\n(.*?)```", re.S)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Iterative LLM-driven browser automation prototype."
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model name (defaults to LLM_MODEL env var or {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"Maximum agent steps (1-{MAX_ALLOWED_STEPS}, default: {DEFAULT_MAX_STEPS}).",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Optional starting HTTP/HTTPS URL included in the initial task context.",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Prompt for user confirmation before executing each generated code block.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not execute generated code; report planned code blocks to stderr.",
    )
    parser.add_argument(
        "task",
        nargs=argparse.REMAINDER,
        help="Task instruction for the agent.",
    )
    return parser


def validate_url(url):
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Invalid --url: only http and https URLs with a host are allowed.")
    return url


def make_client(api_key=None, base_url=None):
    key = api_key if api_key is not None else os.environ.get("LLM_KEY")
    if not key:
        raise ValueError("Missing required environment variable: LLM_KEY")
    url = base_url if base_url is not None else os.environ.get("LLM_URL", DEFAULT_URL)
    return OpenAI(api_key=key, base_url=url)


def retry_call(func, max_retries=MAX_RETRIES, base_delay=1.0, max_delay=16.0):
    for attempt in range(max_retries):
        try:
            return func()
        except RETRYABLE_ERRORS as exc:
            if attempt == max_retries - 1:
                raise
            delay = min(max_delay, base_delay * (2 ** attempt))
            retry_after = None
            response = getattr(exc, "response", None)
            if response is not None and hasattr(response, "headers"):
                header = response.headers.get("retry-after")
                if header:
                    try:
                        retry_after = float(header)
                    except ValueError:
                        retry_after = None
            if retry_after is not None:
                sleep_for = min(max_delay, max(0.0, retry_after))
            else:
                sleep_for = delay + random.uniform(0.0, 0.5)
            time.sleep(sleep_for)
    return func()


def call_llm(client, model, messages):
    return retry_call(
        lambda: client.chat.completions.create(model=model, messages=messages).choices[0].message.content
        or ""
    )


def parse_reply(reply):
    """Parse an LLM reply into ('finish', text), ('code', source), or ('invalid', reason)."""
    if not isinstance(reply, str) or not reply.strip():
        return ("invalid", "Empty model response.")

    matches = _CODE_BLOCK_RE.findall(reply)
    if len(matches) > 1:
        return ("invalid", f"Expected exactly one ```python block, found {len(matches)}.")

    if len(matches) == 1:
        code = matches[0]
        if not code.strip():
            return ("invalid", "Python code block is empty.")
        return ("code", code)

    # Check for unclosed python fence before treating as finish/invalid
    if "```python" in reply:
        return ("invalid", "Malformed or unclosed ```python code block.")

    stripped_lines = [line.lstrip() for line in reply.splitlines()]
    for idx, line in enumerate(stripped_lines):
        if line.startswith("FINISH:"):
            first = line[len("FINISH:"):].strip()
            rest = "\n".join(reply.splitlines()[idx + 1 :]).strip()
            answer = f"{first}\n{rest}".strip() if rest else first
            return ("finish", answer)

    return ("invalid", "No valid ```python block or FINISH: line found.")


def trim_history(messages, max_chars=MAX_HISTORY_CHARS):
    """Keep system + initial user message and drop oldest complete turns if over budget."""
    if len(messages) <= 2:
        return messages

    def total_len(items):
        return sum(len(m.get("content", "")) for m in items)

    header = messages[:2]
    rest = list(messages[2:])
    while len(rest) >= 2 and total_len(header + rest) > max_chars:
        rest = rest[2:]
    return header + rest


def sanitized_env():
    """Return a minimal environment without LLM_KEY for child subprocesses."""
    allowed = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "TERM")
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    return env


def _kill_process_group(proc):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def run_harness(code, harness_cmd="browser-harness", timeout=SUBPROCESS_TIMEOUT, max_bytes=MAX_OUTPUT_BYTES):
    """Run code in harness subprocess with streaming byte cap and process-group cleanup.

    Returns (output_text, timed_out, truncated, harness_missing).
    """
    exe = shutil.which(harness_cmd)
    if not exe:
        return (f"Error: executable '{harness_cmd}' not found on PATH.", False, False, True)

    payload = code + '\nprint("[url]", page_info()["url"])\n'
    proc = subprocess.Popen(
        [exe],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=sanitized_env(),
    )

    chunks = []
    total_bytes = 0
    truncated = False
    timed_out = False
    lock = threading.Lock()

    def reader():
        nonlocal total_bytes, truncated
        assert proc.stdout is not None
        while True:
            data = proc.stdout.read(4096)
            if not data:
                break
            with lock:
                remaining = max_bytes - total_bytes
                if remaining <= 0:
                    truncated = True
                    _kill_process_group(proc)
                    break
                if len(data) > remaining:
                    chunks.append(data[:remaining])
                    total_bytes += remaining
                    truncated = True
                    _kill_process_group(proc)
                    break
                chunks.append(data)
                total_bytes += len(data)

    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()

    try:
        assert proc.stdin is not None
        proc.stdin.write(payload.encode("utf-8", errors="replace"))
        proc.stdin.close()
    except BrokenPipeError:
        pass

    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc)
        proc.wait()

    reader_thread.join(timeout=2)

    output = b"".join(chunks).decode("utf-8", errors="replace")
    if truncated:
        output += f"\n[output truncated at {max_bytes} bytes; process terminated]"
    if timed_out:
        output += f"\n[process timed out after {timeout}s; process group terminated]"
    return (output, timed_out, truncated, False)


def run_agent(
    task,
    client,
    model,
    max_steps=DEFAULT_MAX_STEPS,
    start_url=None,
    harness_cmd="browser-harness",
    approve=False,
    dry_run=False,
    confirm_fn=None,
):
    """Run the agent loop. Returns (exit_code, result_text)."""
    initial_task = f"Start URL: {start_url}\n{task}" if start_url else task
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": initial_task},
    ]

    if confirm_fn is None:
        def confirm_fn(code_block):
            print("--- Proposed code ---\n" + code_block + "\n---------------------", file=sys.stderr)
            try:
                ans = input("Execute this step? [y/N]: ").strip().lower()
            except EOFError:
                return False
            return ans in ("y", "yes")

    for i in range(max_steps):
        msgs = trim_history(msgs)
        try:
            reply = call_llm(client, model, msgs)
        except Exception as exc:
            return (EXIT_API_ERROR, f"LLM request failed: {type(exc).__name__}")

        msgs.append({"role": "assistant", "content": reply})
        kind, payload = parse_reply(reply)

        if kind == "finish":
            return (EXIT_OK, payload)

        if kind == "invalid":
            out = f"Invalid response: {payload}"
            print(f"[step {i + 1}]\n{out}\n", file=sys.stderr)
            msgs.append({"role": "user", "content": f"Output:\n{out}"})
            continue

        if dry_run:
            out = "[dry-run] Code execution skipped by --dry-run."
            print(f"[step {i + 1}] {out}\n{payload}\n", file=sys.stderr)
            msgs.append({"role": "user", "content": f"Output:\n{out}"})
            continue

        if approve and not confirm_fn(payload):
            out = "[denied] User declined to execute this code block."
            print(f"[step {i + 1}] {out}\n", file=sys.stderr)
            msgs.append({"role": "user", "content": f"Output:\n{out}"})
            continue

        out, timed_out, _truncated, missing = run_harness(payload, harness_cmd=harness_cmd)
        if missing:
            return (EXIT_HARNESS_MISSING, out)
        if timed_out:
            return (EXIT_TIMEOUT, out)

        print(f"[step {i + 1}]\n{out}\n")
        msgs.append({"role": "user", "content": f"Output:\n{out}"})

    return (EXIT_MAX_STEPS, "Max steps reached.")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    task = " ".join(args.task).strip()
    if not task:
        print("Error: a non-empty task is required.", file=sys.stderr)
        parser.print_usage(sys.stderr)
        return EXIT_CONFIG

    if args.max_steps < 1 or args.max_steps > MAX_ALLOWED_STEPS:
        print(
            f"Error: --max-steps must be between 1 and {MAX_ALLOWED_STEPS}.",
            file=sys.stderr,
        )
        return EXIT_CONFIG

    start_url = None
    if args.url is not None:
        try:
            start_url = validate_url(args.url)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EXIT_CONFIG

    model = args.model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)

    try:
        client = make_client()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    code, message = run_agent(
        task,
        client,
        model,
        max_steps=args.max_steps,
        start_url=start_url,
        approve=args.approve,
        dry_run=args.dry_run,
    )
    if code == EXIT_OK:
        print(message)
    else:
        print(message, file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
