# bu-mini-agent

Minimal iterative LLM-driven browser automation agent.

## Requirements

- Python 3.10+ (tested on Python 3.14.10)
- `openai>=2.53.0,<3`
- External `browser-harness` executable on `PATH` (not included in this repository)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your API key via environment variable (never commit keys):

```bash
export LLM_KEY="your-api-key"
# Optional:
export LLM_URL="https://api.deepseek.com"
export LLM_MODEL="deepseek-chat"
```

## Usage

```bash
python3 mini.py --help
python3 mini.py --url https://example.com --max-steps 10 "Read the page title"
```

Options:
- `--model`: Model name (defaults to `LLM_MODEL` or `deepseek-chat`).
- `--max-steps`: Maximum agent steps (`1`–`100`, default `25`).
- `--url`: Optional starting `http`/`https` URL included in the initial task context.

## Exit Codes

| Code | Meaning |
|------|---------|
| `0` | Task completed (`FINISH:`) |
| `1` | General error |
| `2` | Configuration / CLI validation error |
| `3` | Max steps reached |
| `4` | `browser-harness` executable not found |
| `5` | Subprocess timed out |
| `6` | LLM API error |

## Notes & Limitations

- Screenshot capture is not available in this wrapper (the previous 1x1 transparent PNG placeholder was removed).
- `browser-harness` is not bundled here; until its implementation is audited, generated Python code should be treated as untrusted.
- Child processes receive a sanitized environment without `LLM_KEY`, bounded output (`16384` bytes), and process-group timeout cleanup.

## Tests

```bash
python3 -m compileall -q .
python3 -m unittest -v test_mini.py
```
