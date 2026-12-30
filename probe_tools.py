"""Inspect tool declaration names in synthetic Codex requests to a loopback mock.

This diagnostic never reads the researcher's Codex home, sends a study prompt
or returns a model response. It reports names only, never raw request bodies.
"""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import tempfile
import threading


# A comparison of feature settings, not a reconstruction of another run.
# https://github.com/RikiyaT/lm_understand-logs/blob/main/harness/codex_config.toml
COMPARISON_FLAGS = """
code_mode collaboration_modes shell_tool unified_exec unified_exec_tty
shell_snapshot view_image image_generation multi_agent apps plugins
remote_plugin browser_use browser_use_external browser_use_full_cdp_access
in_app_browser computer_use code_mode_host skill_search skill_mcp_dependency_install
sleep_tool tool_suggest goals hooks worktrees workspace_dependencies
""".split()


def names(entries, prefix=""):
    for entry in entries:
        name = prefix + entry.get("name", entry["type"])
        if "tools" in entry:
            yield from names(entry["tools"], name + ".")
        else:
            yield name


def declarations(body):
    result = list(names(body.get("tools", [])))
    for item in body.get("input", []):
        if item.get("type") == "additional_tools":
            result.extend(names(item["tools"]))
    return sorted(result)


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/responses":
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.captures.append(declarations(body))
        self.send_error(400, "Local diagnostic complete")


def probe():
    with tempfile.TemporaryDirectory() as td, HTTPServer(("127.0.0.1", 0), Mock) as server:
        root = Path(td)
        work = root / "work"
        work.mkdir()
        env = {"PATH": os.environ["PATH"], "HOME": td, "CODEX_HOME": td}
        config = f'''model_provider = "localcheck"
[model_providers.localcheck]
name = "localcheck"
base_url = "http://127.0.0.1:{server.server_port}/v1"
wire_api = "responses"
request_max_retries = 0
stream_max_retries = 0
'''
        # A temporary config is necessary to select the mock provider.
        base = ["codex", "exec", "--ephemeral", "--skip-git-repo-check",
                "--sandbox", "read-only", "--no-read-memories", "--web-search",
                "disabled", "--model", "gpt-6.3-astra", "--effort", "high", "--json"]
        study = ["--disable", "shell_tool", "--no-subagents"]
        extra = "[agents]\nenabled = false\n[features]\n" + "".join(
            f"{flag} = false\n" for flag in COMPARISON_FLAGS)
        result = {"cli": subprocess.check_output(["codex", "--version"], cwd=work,
                                                 env=env, text=True).strip()}
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for label, flags, settings in [
                ("positive_control", [], ""),
                ("study_switches", study, ""),
                ("study_plus_comparison_flags", study, extra),
            ]:
                (root / "config.toml").write_text(config + settings)
                server.captures = []
                process = subprocess.run(base + flags + ["-"], cwd=work, env=env,
                                         input="Reply with the number one.", text=True,
                                         capture_output=True, timeout=20)
                if len(server.captures) != 1 or process.returncode == 0:
                    raise RuntimeError(f"Inconclusive mock response for {label}")
                result[label] = server.captures[0]
        finally:
            server.shutdown()
            thread.join()
        if not result["positive_control"]:
            raise RuntimeError("The positive control found no declarations")
        return result


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
