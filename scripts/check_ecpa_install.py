"""Exercise the installed PegaFlow wheels with the active ECPA Manager."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import distribution, version
from pathlib import Path
from threading import Thread

EXTENSION = "org.vllm-hust.pegaflow"


class HealthEndpoint(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 503)
        self.end_headers()

    def log_message(self, *_args):
        pass


def check_install(root, port, *, with_vllm):
    cli = Path(sys.executable).with_name(
        "vllm-hust-ext.exe" if os.name == "nt" else "vllm-hust-ext"
    )
    env = os.environ | {
        "VLLM_HUST_EXT_CONFIG": str(root / "state.json"),
        "VLLM_PLUGINS": "ascend",
    }
    profile = root / "profile.json"
    child_output = root / "child.json"
    host = ["vllm", "serve", "example-model"]

    def run(*args, check=True):
        result = subprocess.run(
            [str(cli), *args],
            env=env,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if check and result.returncode:
            raise RuntimeError(f"{args}: {result.stderr or result.stdout}")
        return result

    def configure(path):
        profile.write_text(
            json.dumps(
                {
                    "grpc_endpoint": "http://127.0.0.1:50055",
                    "health_url": f"http://127.0.0.1:{port}/{path}",
                    "kv_role": "kv_both",
                }
            )
        )
        run("extension", "configure", EXTENSION, "--file", str(profile))

    runtime = distribution("pegaflow-llm-npu")
    descriptor = runtime.locate_file(
        "pegaflow/ecpa_bundle/vllm-hust-extension-v0.3.json"
    )
    assert json.loads(descriptor.read_text())["schema_version"] == "0.3"
    [bundle] = json.loads(run("extension", "list", "--json").stdout)
    assert (
        bundle["bundle_id"],
        bundle["distribution"],
        bundle["activation_ready"],
    ) == (EXTENSION, "pegaflow-llm-npu", True)
    run("extension", "inspect", EXTENSION)
    run("extension", "validate", EXTENSION)
    off = json.loads(run("run", "--dry-run", "--", *host).stdout)
    assert off["command"] == host
    configure("unavailable")
    run("extension", "enable", EXTENSION)
    child = [
        sys.executable,
        "-I",
        "-c",
        (
            "import json,os,pathlib,sys; pathlib.Path(sys.argv[1]).write_text("
            "json.dumps([os.getenv('VLLM_PLUGINS'),sys.argv[2:]]))"
        ),
        str(child_output),
    ]
    unhealthy = json.loads(run("extension", "check", EXTENSION).stdout)["states"]
    assert "degraded" in unhealthy and "healthy" not in unhealthy
    refused = run("run", "--", *child, check=False)
    assert refused.returncode == 2 and "health is not verified" in refused.stderr
    assert not child_output.exists()

    configure("health")
    healthy = json.loads(run("extension", "check", EXTENSION).stdout)["states"]
    assert (
        "healthy" in healthy
        and "compatible" in healthy
        and "runtime_effective" not in healthy
    )
    run("extension", "plan", EXTENSION)
    run("extension", "render", EXTENSION)
    dry = json.loads(run("run", "--dry-run", "--", *host).stdout)
    args = dry["command"][len(host) :]
    assert dry["command"][: len(host)] == host and len(args) == 2
    assert args[0] == "--kv-transfer-config"
    connector = json.loads(args[1])
    assert connector == {
        "kv_connector": "PegaKVConnector",
        "kv_connector_module_path": "pegaflow.connector",
        "kv_connector_extra_config": {
            "pegaflow.host": "http://127.0.0.1",
            "pegaflow.port": 50055,
        },
        "kv_role": "kv_both",
    }
    assert dry["environment"]["VLLM_PLUGINS"] == "ascend,pegaflow"
    run("run", "--", *child)
    plugins, argv = json.loads(child_output.read_text())
    assert plugins == "ascend,pegaflow" and argv == args
    host_result = root / "host.json"
    host_probe = [
        sys.executable,
        str(Path(__file__).with_name("check_ecpa_host.py")),
        str(host_result),
    ]
    observations = {}
    if with_vllm:
        run("run", "--", *host_probe)
        observations["enabled_vllm"] = json.loads(host_result.read_text())
        assert (
            observations["enabled_vllm"]["resolved"]
            == "pegaflow.connector.PegaKVConnector"
        )
        host_result.unlink()
    run("extension", "disable", EXTENSION)
    assert json.loads(run("run", "--dry-run", "--", *host).stdout)["command"] == host
    run("run", "--", *child)
    assert json.loads(child_output.read_text()) == ["ascend", []]
    if with_vllm:
        run("run", "--", *host_probe)
        observations["disabled_vllm"] = json.loads(host_result.read_text())
        assert observations["disabled_vllm"]["resolved"] is None
    run("extension", "forget", EXTENSION)
    print(
        json.dumps(
            {
                "manager": version("vllm-hust-ext"),
                "provider": version("vllm-hust-pegaflow-provider"),
                "runtime": runtime.version,
                "schema": "0.3",
                "bundle": bundle["bundle_id"],
                "health_fixture_503": "launch refused",
                "health_fixture_200": "passed",
                "enabled_child_plugins": plugins,
                "enabled_child_connector": connector["kv_connector"],
                "disabled_child_plugins": "ascend",
                "disabled_child_extra_args": [],
                **observations,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-vllm",
        action="store_true",
        help="also test the installed vLLM loader and connector factory in enabled and disabled host processes",
    )
    options = parser.parse_args()
    with (
        tempfile.TemporaryDirectory() as state,
        ThreadingHTTPServer(("127.0.0.1", 0), HealthEndpoint) as server,
    ):
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            check_install(Path(state), server.server_port, with_vllm=options.with_vllm)
        finally:
            server.shutdown()
            thread.join()
