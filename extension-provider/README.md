# PegaFlow Provider for vLLM-HUST Extension Manager

The runtime wheel supplies the PegaFlow connector, the `vllm.general_plugins:pegaflow` entry point and the ECPA Manifest 0.3 bundle. The provider wheel supplies `vllm_hust_ext.providers:pegaflow` and translates the operator configuration into `--kv-transfer-config`. The external operator runs PegaFlow Server.

## Build and install

Use the same Python environment for vLLM-HUST, the Ascend plugin and both PegaFlow wheels. Build on the target platform with the pinned Rust toolchain, protobuf compiler and CANN development libraries. From the repository root:

```bash
python -m pip install build "maturin>=1.15,<2"
./scripts/build-wheel.sh --release --no-default-features --features ascend
python -m build --wheel extension-provider --outdir dist-provider
python -m pip install \
  "https://github.com/vLLM-HUST/extension-manager/releases/download/v0.3.0/vllm_hust_ext-0.3.0-py3-none-any.whl#sha256=10ba92df1675fa8355bdcba659e2a558b815a85f5b40a22ef56b6efd0c36e8d5" \
  target/wheels/pegaflow_llm_npu-0.23.4-*.whl \
  dist-provider/vllm_hust_pegaflow_provider-0.3.0-*.whl
python -m pip check
```

The supported test baselines are the [Manager 0.3.0 release](https://github.com/vLLM-HUST/extension-manager/releases/tag/v0.3.0) and the [pinned 0.3.1.dev1 development revision](https://github.com/vLLM-HUST/extension-manager/commit/b544e54aa3a684d043d9d4216a1bdf10cbde4087). Use the release for the walkthrough. Build wheels from this checkout in clean output directories. Only the runtime wheel advertises the bundle. Both wheels are needed for managed operations.

## Configure and run

Have the service operator start the matching PegaFlow Server. Save the following as `pegaflow.json`, using the HTTP health and gRPC addresses reachable from the vLLM processes.

```json
{
  "health_url": "http://127.0.0.1:9091/health",
  "grpc_endpoint": "http://127.0.0.1:50055",
  "kv_role": "kv_both"
}
```

```bash
EXT=org.vllm-hust.pegaflow
export VLLM_HUST_EXT_CONFIG="$PWD/pegaflow-manager-state.json"
vllm-hust-ext extension list
vllm-hust-ext extension validate "$EXT"
vllm-hust-ext extension configure "$EXT" --file pegaflow.json
vllm-hust-ext extension check "$EXT"
vllm-hust-ext extension enable "$EXT"
MODEL=/path/to/model
vllm-hust-ext run --dry-run -- vllm serve "$MODEL"
vllm-hust-ext run -- vllm serve "$MODEL"
```

Look for `healthy` in `check` and `PegaKVConnector` in the preview. A failed required health check blocks launch. With vLLM running, send a request and inspect the host and connector logs for execution in the target process. To roll back, stop the vLLM process you started, run `vllm-hust-ext extension disable "$EXT"` and repeat the preview. Start a fresh vLLM process to pick up the new configuration. A manually supplied connector or plugin selection is managed separately. Use the same explicit `PYTHONHASHSEED` on replicas sharing prefix hashes.

## Reproduce the install check

In a fresh environment with only the two PegaFlow wheels and the selected Manager installed, run `python -I scripts/check_ecpa_install.py` from the repository root. The check uses a local HTTP fixture and captures arguments in a supervised child process. It verifies discovery, health gating, delivery of the connector configuration, and disable on the next launch. Device and model execution require the target vLLM/Ascend environment.

In the target vLLM-HUST environment, pass `--with-vllm` to the same command to load the real general plugin and resolve its connector with `KVConnectorFactory`. The check starts a fresh host process after disable and verifies that the connector is no longer registered. This exercises class loading without starting a model.
