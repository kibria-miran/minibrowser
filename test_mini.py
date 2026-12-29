import os
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import mini


class TestCLI(unittest.TestCase):
    def test_help_works_without_llm_key(self):
        env = {k: v for k, v in os.environ.items() if k != "LLM_KEY"}
        proc = subprocess.run(
            [sys.executable, "mini.py", "--help"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("usage:", proc.stdout.lower())

    def test_missing_task_rejected(self):
        code = mini.main([])
        self.assertEqual(code, mini.EXIT_CONFIG)

    def test_whitespace_task_rejected(self):
        code = mini.main(["   ", "\t"])
        self.assertEqual(code, mini.EXIT_CONFIG)

    def test_invalid_max_steps_rejected(self):
        self.assertEqual(mini.main(["--max-steps", "0", "do thing"]), mini.EXIT_CONFIG)
        self.assertEqual(mini.main(["--max-steps", "-5", "do thing"]), mini.EXIT_CONFIG)
        self.assertEqual(
            mini.main(["--max-steps", str(mini.MAX_ALLOWED_STEPS + 1), "do thing"]),
            mini.EXIT_CONFIG,
        )

    def test_invalid_url_scheme_rejected(self):
        self.assertEqual(mini.main(["--url", "file:///etc/passwd", "do thing"]), mini.EXIT_CONFIG)
        self.assertEqual(mini.main(["--url", "javascript:alert(1)", "do thing"]), mini.EXIT_CONFIG)

    def test_missing_llm_key_fails_cleanly(self):
        with patch.dict(os.environ, {}, clear=True):
            code = mini.main(["valid task"])
        self.assertEqual(code, mini.EXIT_CONFIG)


class TestParser(unittest.TestCase):
    def test_valid_python_block(self):
        kind, payload = mini.parse_reply("Sure:\n```python\nprint(1)\n```")
        self.assertEqual(kind, "code")
        self.assertEqual(payload, "print(1)\n")

    def test_multiple_python_blocks_rejected(self):
        reply = "```python\nprint(1)\n```\n```python\nprint(2)\n```"
        kind, _ = mini.parse_reply(reply)
        self.assertEqual(kind, "invalid")

    def test_empty_python_block_rejected(self):
        kind, _ = mini.parse_reply("```python\n   \n```")
        self.assertEqual(kind, "invalid")

    def test_malformed_fence_rejected(self):
        kind, _ = mini.parse_reply("```python\nprint(1)")
        self.assertEqual(kind, "invalid")

    def test_finish_response(self):
        kind, payload = mini.parse_reply("FINISH: Done.\nDetails here.")
        self.assertEqual(kind, "finish")
        self.assertEqual(payload, "Done.\nDetails here.")

    def test_finish_inside_code_is_code_not_finish(self):
        kind, payload = mini.parse_reply("```python\nprint('FINISH: fake')\n```")
        self.assertEqual(kind, "code")
        self.assertIn("FINISH: fake", payload)

    def test_empty_reply_invalid(self):
        kind, _ = mini.parse_reply("   ")
        self.assertEqual(kind, "invalid")


class TestRetry(unittest.TestCase):
    def test_retries_transient_error(self):
        attempts = {"count": 0}

        def flaky():
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise mini.APIConnectionError(request=MagicMock())
            return "ok"

        with patch("mini.time.sleep"):
            result = mini.retry_call(flaky, max_retries=3, base_delay=0.01)
        self.assertEqual(result, "ok")
        self.assertEqual(attempts["count"], 3)

    def test_does_not_retry_permanent_error(self):
        attempts = {"count": 0}

        def permanent():
            attempts["count"] += 1
            raise ValueError("bad input")

        with self.assertRaises(ValueError):
            mini.retry_call(permanent, max_retries=3, base_delay=0.01)
        self.assertEqual(attempts["count"], 1)


class TestHistory(unittest.TestCase):
    def test_trim_history_preserves_header_and_bounds_size(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        for i in range(10):
            msgs.append({"role": "assistant", "content": "a" * 100})
            msgs.append({"role": "user", "content": "u" * 100})
        trimmed = mini.trim_history(msgs, max_chars=500)
        self.assertEqual(trimmed[0]["content"], "sys")
        self.assertEqual(trimmed[1]["content"], "task")
        self.assertLessEqual(sum(len(m["content"]) for m in trimmed), 500)


class TestHarness(unittest.TestCase):
    def test_missing_harness(self):
        out, timed_out, truncated, missing = mini.run_harness(
            "print(1)", harness_cmd="nonexistent-harness-xyz-12345"
        )
        self.assertTrue(missing)
        self.assertFalse(timed_out)
        self.assertFalse(truncated)
        self.assertIn("not found", out)

    def test_sanitized_env_excludes_llm_key(self):
        with patch.dict(os.environ, {"LLM_KEY": "super-secret", "PATH": "/usr/bin"}):
            env = mini.sanitized_env()
        self.assertNotIn("LLM_KEY", env)
        self.assertEqual(env["PATH"], "/usr/bin")

    def test_output_truncation_and_kill(self):
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".py") as f:
            f.write("#!/usr/bin/env python3\nprint('A' * 50000, flush=True)\n")
            path = f.name
        try:
            os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
            out, timed_out, truncated, missing = mini.run_harness(
                "pass", harness_cmd=path, timeout=5, max_bytes=1024
            )
            self.assertFalse(missing)
            self.assertFalse(timed_out)
            self.assertTrue(truncated)
            self.assertIn("output truncated at 1024 bytes", out)
        finally:
            os.unlink(path)

    def test_timeout_kills_process(self):
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".py") as f:
            f.write("#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n")
            path = f.name
        try:
            os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
            out, timed_out, _truncated, missing = mini.run_harness(
                "pass", harness_cmd=path, timeout=1, max_bytes=1024
            )
            self.assertFalse(missing)
            self.assertTrue(timed_out)
            self.assertIn("timed out", out)
        finally:
            os.unlink(path)


class TestAgentLoop(unittest.TestCase):
    def test_finish_on_first_reply(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value.choices[0].message.content = (
            "FINISH: Hello world"
        )
        code, result = mini.run_agent("say hi", mock_client, "test-model", max_steps=3)
        self.assertEqual(code, mini.EXIT_OK)
        self.assertEqual(result, "Hello world")

    def test_max_steps_reached(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value.choices[0].message.content = (
            "not a valid reply"
        )
        code, result = mini.run_agent("loop", mock_client, "test-model", max_steps=2)
        self.assertEqual(code, mini.EXIT_MAX_STEPS)
        self.assertEqual(result, "Max steps reached.")

    def test_dry_run_skips_execution(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(content="```python\nprint(1)\n```"))]),
            MagicMock(choices=[MagicMock(message=MagicMock(content="FINISH: Done dry run"))]),
        ]
        code, result = mini.run_agent("task", mock_client, "test-model", max_steps=3, dry_run=True)
        self.assertEqual(code, mini.EXIT_OK)
        self.assertEqual(result, "Done dry run")

    def test_approve_denied_skips_execution(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(content="```python\nprint(1)\n```"))]),
            MagicMock(choices=[MagicMock(message=MagicMock(content="FINISH: Stopped safely"))]),
        ]
        code, result = mini.run_agent(
            "task",
            mock_client,
            "test-model",
            max_steps=3,
            approve=True,
            confirm_fn=lambda _code: False,
        )
        self.assertEqual(code, mini.EXIT_OK)
        self.assertEqual(result, "Stopped safely")


if __name__ == "__main__":
    unittest.main()
