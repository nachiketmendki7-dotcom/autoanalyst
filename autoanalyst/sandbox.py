"""Run untrusted, LLM-written Python code inside a locked-down Docker container.

Why: the LLM can write anything, including code that deletes files, sends
data over the internet, or eats all the RAM. So we never run its code on
our own machine directly. Each script runs in a throw-away container that:

  --network none            has no internet or network at all
  --memory / --memory-swap  is killed if it uses more RAM than allowed
  --cpus                    gets at most N CPU cores
  --pids-limit              cannot start more than N processes/threads
  --read-only               cannot change any file in the container...
  --tmpfs /tmp              ...except a small scratch folder in RAM
  --cap-drop ALL            has no special Linux privileges
  --security-opt no-new-privileges   cannot gain privileges later (e.g. via sudo)
  --user 1000:1000          runs as an ordinary user, not root
  /data  (read-only)        can read the dataset but not modify it
  /output (writable)        the ONLY place it can save results
  --rm                      is deleted as soon as it finishes

On top of that we enforce a wall-clock timeout from outside the container.
"""
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .config import PROJECT_ROOT

KEEP_CHARS = 20_000  # how much of stdout/stderr we keep per run


@dataclass
class RunResult:
    exit_code: int | None    # 0 means the script finished without error
    stdout: str              # everything the script printed
    stderr: str              # error messages / tracebacks
    timed_out: bool
    seconds: float

    @property
    def ok(self):
        return self.exit_code == 0 and not self.timed_out

    def failure_reason(self):
        """A one-line, human-readable explanation of what went wrong."""
        if self.timed_out:
            return "The script was stopped because it ran past the time limit."
        if self.exit_code == 137:
            return ("The script was killed (exit code 137), most likely because it "
                    "used more memory than the sandbox allows.")
        if self.exit_code != 0:
            return f"The script crashed with exit code {self.exit_code}."
        return ""


class DockerSandbox:
    def __init__(self, sandbox_cfg):
        self.cfg = sandbox_cfg
        self.image = sandbox_cfg["image"]

    # ------------------------------------------------------------------
    def check_ready(self, build_if_missing=True):
        """Make sure Docker is running and the sandbox image exists."""
        try:
            subprocess.run(["docker", "version"], capture_output=True, check=True, timeout=30)
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            raise RuntimeError("Docker is not available. Start Docker (or open the "
                               "project in GitHub Codespaces) and try again.")

        found = subprocess.run(["docker", "image", "inspect", self.image],
                               capture_output=True).returncode == 0
        if not found:
            if not build_if_missing:
                raise RuntimeError(f"Docker image {self.image} not found.")
            print(f"Building sandbox image {self.image} (first time only, ~1-2 min)...")
            # --network host only lets the build download libraries; the
            # containers that run the LLM's code still get --network none.
            subprocess.run(["docker", "build", "--network", "host", "-t", self.image,
                            str(PROJECT_ROOT / "sandbox")], check=True)

    # ------------------------------------------------------------------
    def run(self, code, data_dir, attempt_dir):
        """Run `code` (a string of Python) in a fresh container.

        data_dir     folder holding train.csv / test.csv  -> mounted at /data (read-only)
        attempt_dir  folder for this attempt; we create:
                       attempt_dir/code/main.py  -> mounted at /work (read-only)
                       attempt_dir/output/       -> mounted at /output (writable)
        """
        attempt_dir = Path(attempt_dir).resolve()
        code_dir = attempt_dir / "code"
        out_dir = attempt_dir / "output"
        code_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_dir.chmod(0o777)  # let the container's ordinary user write here
        (code_dir / "main.py").write_text(code, encoding="utf-8")

        name = f"autoanalyst-{uuid.uuid4().hex[:12]}"
        c = self.cfg
        command = [
            "docker", "run", "--rm", "--name", name,
            "--network", "none",
            "--memory", c["memory"], "--memory-swap", c["memory"],
            "--cpus", str(c["cpus"]),
            "--pids-limit", str(c["pids_limit"]),
            "--read-only",
            "--tmpfs", "/tmp:rw,size=64m,mode=1777",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "1000:1000",
            "--mount", f"type=bind,source={Path(data_dir).resolve()},target=/data,readonly",
            "--mount", f"type=bind,source={code_dir},target=/work,readonly",
            "--mount", f"type=bind,source={out_dir},target=/output",
            # One thread per maths library, matching the 1-CPU limit.
            "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "MKL_NUM_THREADS=1", "-e", "PYTHONUNBUFFERED=1",
            self.image, "python", "/work/main.py",
        ]

        started = time.time()
        try:
            proc = subprocess.run(command, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace",
                                  timeout=c["timeout_seconds"])
            return RunResult(proc.returncode, proc.stdout[-KEEP_CHARS:],
                             proc.stderr[-KEEP_CHARS:], False,
                             round(time.time() - started, 2))
        except subprocess.TimeoutExpired as e:
            # Stopping the `docker run` command does not stop the container,
            # so we kill the container by name.
            subprocess.run(["docker", "kill", name], capture_output=True)
            out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            return RunResult(None, out[-KEEP_CHARS:], err[-KEEP_CHARS:], True,
                             round(time.time() - started, 2))
