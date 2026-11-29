"""Prove the sandbox's security limits actually hold."""
import subprocess

from autoanalyst.sandbox import DockerSandbox
from tests.conftest import IRIS, needs_docker

pytestmark = needs_docker


def sandbox(config, **overrides):
    return DockerSandbox({**config["sandbox"], **overrides})


def test_normal_script_reads_data_and_writes_output(config, tmp_path):
    code = ('import pandas as pd\nprint(len(pd.read_csv("/data/train.csv")))\n'
            'open("/output/result.txt", "w").write("ok")\n')
    r = sandbox(config).run(code, IRIS, tmp_path / "a")
    assert r.ok and r.stdout.strip() == "120"
    assert (tmp_path / "a" / "output" / "result.txt").read_text() == "ok"


def test_no_network(config, tmp_path):
    code = ("import socket\n"
            "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=3); print('OPEN')\n"
            "except OSError: print('BLOCKED')\n"
            "try:\n    socket.gethostbyname('example.com'); print('DNS')\n"
            "except OSError: print('NO_DNS')\n")
    r = sandbox(config).run(code, IRIS, tmp_path / "a")
    assert "BLOCKED" in r.stdout and "NO_DNS" in r.stdout


def test_cannot_write_outside_output(config, tmp_path):
    code = ("for p in ['/data/train.csv', '/work/main.py', '/etc/passwd', '/usr/x']:\n"
            "    try:\n        open(p, 'a').write('x'); print('WROTE', p)\n"
            "    except OSError:\n        print('DENIED', p)\n")
    r = sandbox(config).run(code, IRIS, tmp_path / "a")
    assert r.stdout.count("DENIED") == 4 and "WROTE" not in r.stdout


def test_not_root(config, tmp_path):
    r = sandbox(config).run("import os; print(os.getuid())", IRIS, tmp_path / "a")
    assert r.stdout.strip() == "1000"


def test_memory_cap_kills_greedy_code(config, tmp_path):
    code = "x = []\nfor _ in range(100):\n    x.append(bytearray(10**7))\nprint('survived')\n"
    r = sandbox(config, memory="256m").run(code, IRIS, tmp_path / "a")
    assert r.exit_code == 137 and "survived" not in r.stdout
    assert "memory" in r.failure_reason()


def test_timeout_stops_and_removes_container(config, tmp_path):
    r = sandbox(config, timeout_seconds=3).run("import time\ntime.sleep(60)\n", IRIS, tmp_path / "a")
    assert r.timed_out and r.seconds < 15
    left = subprocess.run(["docker", "ps", "-q", "--filter", "name=autoanalyst-"],
                          capture_output=True, text=True).stdout.strip()
    assert left == ""


def test_process_limit(config, tmp_path):
    code = ("import threading, time\nts = []\ntry:\n"
            "    for _ in range(500):\n"
            "        t = threading.Thread(target=time.sleep, args=(3,)); t.start(); ts.append(t)\n"
            "    print('ALL')\nexcept RuntimeError:\n    print('LIMITED', len(ts))\n")
    r = sandbox(config).run(code, IRIS, tmp_path / "a")
    assert "LIMITED" in r.stdout
