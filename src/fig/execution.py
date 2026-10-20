"""Bounded execution of engineering checks, separate from agent declarations.

Local execution is for trusted development; Docker is the publication boundary.
Neither backend receives model credentials. Commands are argv, never shell text.
"""
import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

# The run tool keeps a 64,000-character tail so replies stay bounded; probe contracts (a full
# native-termination trace with before/after audits per receipt) are read in full up to this.
TOOL_OUTPUT_LIMIT = 64000
PROBE_OUTPUT_LIMIT = 16_000_000


def digest_output(result):
    """A receipt whose large stdout is summarised by size and hash; the parsed artifact is archived elsewhere."""
    text = result.get("output") or ""
    return {**result, "output": f"[{len(text):,} characters; sha256 {hashlib.sha256(text.encode()).hexdigest()}]",
            "output_characters": len(text)}


class CheckRunner:
    def __init__(self, *, backend="docker", image=None, timeout=120, python=None):
        if backend not in {"local", "docker"}:
            raise ValueError("Execution backend must be local or docker")
        if backend == "docker" and not image:
            raise ValueError("Docker execution requires an explicit image")
        if not 1 <= timeout <= 1800:
            raise ValueError("Check timeout must be 1..1800 seconds")
        self.backend, self.image, self.timeout = backend, image, timeout
        self.python = python or sys.executable

    @property
    def configuration(self):
        return dict(backend=self.backend, image=self.image, timeout=self.timeout,
                    python=self.python if self.backend == "local" else "python")

    def run(self, argv, workspace, game_root, *, output_limit=TOOL_OUTPUT_LIMIT):
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x for x in argv):
            raise ValueError("Check command must be a nonempty argv array")
        workspace, game_root = Path(workspace).resolve(), Path(game_root).resolve()
        if self.backend == "local":
            args = [x.replace("{workspace}", str(workspace)).replace("{games}", str(game_root))
                    .replace("{python}", self.python) for x in argv]
            # Generated producers import fig.evaluators.traces; expose this orchestrator's own
            # library (the one library_hashes pin) ahead of any copy shipped inside game_root.
            library_root = str(Path(__file__).resolve().parents[1])
            env = {"PATH": os.defpath, "LANG": "C.UTF-8", "PYTHONHASHSEED": "0",
                   "PYTHONPATH": os.pathsep.join([str(workspace), library_root, str(game_root)]),
                   "FIG_GAME_ROOT": str(game_root)}
            name = None
        else:
            name = "fig-check-" + uuid.uuid4().hex
            args = ["docker", "run", "--rm", "--name", name, "--network=none", "--read-only",
                    "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=128",
                    "--memory=2g", "--cpus=2", "--user", f"{os.getuid()}:{os.getgid()}",
                    "--tmpfs", "/tmp:rw,nosuid,size=256m", "-v", f"{workspace}:/work:rw",
                    "-v", f"{game_root}:/games:ro", "-w", "/work",
                    "-e", "FIG_GAME_ROOT=/games", "-e", "PYTHONPATH=/work:/games",
                    "-e", "PYTHONHASHSEED=0", self.image]
            args += [x.replace("{workspace}", "/work").replace("{games}", "/games")
                     .replace("{python}", "python") for x in argv]
            env = {"PATH": os.environ.get("PATH", os.defpath), "HOME": os.environ.get("HOME", "/tmp")}
        timed_out = False
        with tempfile.TemporaryDirectory(prefix="fig-runtime-") as bootstrap, tempfile.TemporaryFile() as output:
            if self.backend == "local":
                # Generated native adapters sometimes prepend game_root to PYTHONPATH/sys.path.
                # That checkout can contain an archived Fig. Pin the orchestrator package before
                # executing generated code so engineering checks and live workers use the same API.
                Path(bootstrap, "sitecustomize.py").write_text(
                    "import sys\n"
                    + f"sys.path.insert(0, {library_root!r})\n"
                    + "import fig\nsys.path.pop(0)\n"
                )
                env["PYTHONPATH"] = os.pathsep.join([bootstrap, env["PYTHONPATH"]])
            process = subprocess.Popen(args, cwd=workspace, env=env, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                if name:
                    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=20, check=False)
            size = output.tell()
            output.seek(max(0, size - output_limit))
            text = output.read(output_limit).decode(errors="replace")
        return {"argv": argv, "exit_code": process.returncode, "timed_out": timed_out,
                "output": text, "output_truncated": size > output_limit,
                "passed": process.returncode == 0 and not timed_out,
                "runner": self.configuration}
