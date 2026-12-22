"""Exercise the real EdgeOne deployment step with local CLI and sleep fakes."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[2]
TOKEN = "test-only token with spaces"
AXIOS_522_LOG = (
    "[cli][✔] Using provided API token for deployment...\n"
    "[cli][✘] check and set region failed: AxiosError: Request failed with status code 522\n"
    "[cli][✘] Deployment failed: Invalid EDGEONE_PAGES_API_TOKEN. "
    'Please provide a valid API token with --token or login first with "edgeone login". '
    "For more information, please refer to https://edgeone.ai/document/177158578324279296"
)
EXPECTED_ARGUMENTS = [
    "--yes", "edgeone@1.7.11", "makers", "deploy", "docs/.vitepress/dist",
    "-n", "hugging-infra", "-t", TOKEN,
]
FAKE_NPX = """
import json
import os
from pathlib import Path
import sys

calls = Path(os.environ["EDGEONE_TEST_NPX_CALLS"])
attempt = len(calls.read_text().splitlines())
with calls.open("a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
responses = json.loads(os.environ["EDGEONE_TEST_RESPONSES"])
status, message = responses[attempt]
print(message, file=sys.stderr)
sys.exit(status)
"""
FAKE_SLEEP = """
import json
import os
import sys

with open(os.environ["EDGEONE_TEST_SLEEP_CALLS"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
"""


class EdgeOneDeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = yaml.safe_load((ROOT / ".github/workflows/deploy.yml").read_text())
        steps = workflow["jobs"]["build-and-deploy"]["steps"]
        cls.deploy_step = next(step for step in steps if step.get("name") == "Deploy to EdgeOne")

    def run_deployment(self, responses, token=TOKEN):
        with tempfile.TemporaryDirectory(prefix="edgeone-deployment-test-") as temporary:
            directory = Path(temporary)
            binaries = directory / "bin"
            binaries.mkdir()
            for name, source in (("npx", FAKE_NPX), ("sleep", FAKE_SLEEP)):
                executable = binaries / name
                executable.write_text(f"#!{sys.executable}\n" + source)
                executable.chmod(0o755)

            npx_log = directory / "npx.jsonl"
            sleep_log = directory / "sleep.jsonl"
            npx_log.write_text("")
            sleep_log.write_text("")
            environment = {
                "PATH": str(binaries) + os.pathsep + os.defpath,
                "TMPDIR": str(directory),
                "EDGEONE_TEST_NPX_CALLS": str(npx_log),
                "EDGEONE_TEST_SLEEP_CALLS": str(sleep_log),
                "EDGEONE_TEST_RESPONSES": json.dumps(responses),
            }
            if token is not None:
                environment["EDGEONE_API_TOKEN"] = token
            result = subprocess.run(
                ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", self.deploy_step["run"]],
                cwd=directory, env=environment, capture_output=True, text=True, timeout=10,
            )
            calls = [json.loads(line) for line in npx_log.read_text().splitlines()]
            sleeps = [json.loads(line) for line in sleep_log.read_text().splitlines()]
        return result, calls, sleeps

    def test_522_retries_and_returns_success(self):
        result, calls, sleeps = self.run_deployment([
            (17, "API request failed (522)"),
            (0, "Deployment succeeded"),
        ])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(calls, [EXPECTED_ARGUMENTS] * 2)
        self.assertEqual(sleeps, [["30"]])
        self.assertIn("Deployment succeeded", result.stdout)
        self.assertEqual(
            self.deploy_step["env"]["EDGEONE_API_TOKEN"], "${{ secrets.EDGEONE_API_TOKEN }}"
        )

    def test_three_522_failures_preserve_the_last_cli_exit_code(self):
        for message in ("API request failed (522)", AXIOS_522_LOG):
            with self.subTest(message=message):
                result, calls, sleeps = self.run_deployment([
                    (17, message),
                    (23, message),
                    (41, message),
                ])
                self.assertEqual(result.returncode, 41, result.stdout + result.stderr)
                self.assertEqual(calls, [EXPECTED_ARGUMENTS] * 3)
                self.assertEqual(sleeps, [["30"], ["60"]])

    def test_invalid_token_without_5xx_fails_without_retry(self):
        result, calls, sleeps = self.run_deployment([(9, "InvalidToken")])
        self.assertEqual(result.returncode, 9, result.stdout + result.stderr)
        self.assertEqual(calls, [EXPECTED_ARGUMENTS])
        self.assertEqual(sleeps, [])
        self.assertIn("InvalidToken", result.stdout)

    def test_missing_token_fails_before_starting_cli(self):
        result, calls, sleeps = self.run_deployment([], token=None)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(calls, [])
        self.assertEqual(sleeps, [])
        self.assertIn("EDGEONE_API_TOKEN is not configured", result.stdout)

    def test_522_wrapped_as_invalid_token_still_retries(self):
        result, calls, sleeps = self.run_deployment([
            (17, "API request failed (522)\nInvalidToken"),
            (0, "Deployment succeeded"),
        ])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(calls, [EXPECTED_ARGUMENTS] * 2)
        self.assertEqual(sleeps, [["30"]])

    def test_axios_522_wrapped_as_invalid_token_still_retries(self):
        result, calls, sleeps = self.run_deployment([
            (1, AXIOS_522_LOG),
            (0, "Deployment succeeded"),
        ])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(calls, [EXPECTED_ARGUMENTS] * 2)
        self.assertEqual(sleeps, [["30"]])

    def test_axios_other_server_errors_retry(self):
        for status in (502, 503, 504):
            with self.subTest(status=status):
                result, calls, sleeps = self.run_deployment([
                    (1, f"AxiosError: Request failed with status code {status}"),
                    (0, "Deployment succeeded"),
                ])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(calls, [EXPECTED_ARGUMENTS] * 2)
                self.assertEqual(sleeps, [["30"]])

    def test_authentication_http_errors_fail_without_retry(self):
        for status in (401, 403):
            for message in (
                f"API request failed ({status})",
                f"AxiosError: Request failed with status code {status}",
            ):
                with self.subTest(message=message):
                    result, calls, sleeps = self.run_deployment([(9, message)])
                    self.assertEqual(result.returncode, 9, result.stdout + result.stderr)
                    self.assertEqual(calls, [EXPECTED_ARGUMENTS])
                    self.assertEqual(sleeps, [])

    def test_retry_stops_if_next_attempt_reports_only_invalid_token(self):
        result, calls, sleeps = self.run_deployment([
            (1, AXIOS_522_LOG),
            (9, "Invalid EDGEONE_PAGES_API_TOKEN"),
        ])
        self.assertEqual(result.returncode, 9, result.stdout + result.stderr)
        self.assertEqual(calls, [EXPECTED_ARGUMENTS] * 2)
        self.assertEqual(sleeps, [["30"]])


if __name__ == "__main__":
    unittest.main()
