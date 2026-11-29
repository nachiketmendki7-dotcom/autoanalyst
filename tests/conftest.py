"""Shared test setup.   Run all tests:  pytest -v

Docker tests use the image in AA_SANDBOX_IMAGE (default: the normal sandbox
image) and are skipped automatically if Docker is not running.
"""
import os
import subprocess

import pytest

from autoanalyst.config import PROJECT_ROOT, load_config
from tests.fake_llm_server import FakeLLM

IMAGE = os.environ.get("AA_SANDBOX_IMAGE", "autoanalyst-sandbox:latest")


def docker_ok():
    try:
        return subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True,
                              timeout=20).returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


needs_docker = pytest.mark.skipif(not docker_ok(), reason=f"Docker or image {IMAGE} not available")


@pytest.fixture
def config(tmp_path):
    cfg = load_config()
    cfg["sandbox"]["image"] = IMAGE
    cfg["llm"]["min_seconds_between_calls"] = 0
    cfg["agent"]["runs_dir"] = str(tmp_path / "runs")
    return cfg


@pytest.fixture
def fake_llm():
    """Start a fake LLM server for a given scenario; stop it after the test."""
    servers = []

    def start(scenario):
        s = FakeLLM(scenario).start()
        servers.append(s)
        return s

    yield start
    for s in servers:
        s.stop()


def point_at(config, server):
    config["model"] = {"profile_name": "fake", "model": "fake-model", "base_url": server.base_url,
                       "api_key_env": None, "price_input_per_1m": 0.30, "price_output_per_1m": 2.50}
    return config


IRIS = PROJECT_ROOT / "data" / "iris"
