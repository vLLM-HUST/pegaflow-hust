# Pegaflow

Historical data for the migrated batch is in [benchmark custody](EVIDENCE.md),
with pinned hashes and an external-directory downloader. Source/runtime behavior is unchanged.

PegaFlow is an external KV-cache storage and transfer system. Its vLLM
connectors are adapters to that system; the server itself is not an in-process
vLLM plugin. The `pegaflow-llm-npu` wheel owns both its vLLM general-plugin
entry point and its static ECPA Bundle descriptor. The optional
`extension-provider/` package supplies read-only `check`, `plan`, and `render`
operations. Both wheels are required for ECPA management; service lifecycle
and stored data remain controlled by the external operator. Follow the
[Extension Manager setup and launch walkthrough](extension-provider/README.md)
for the ECPA 0.3 manifest and paired wheels.

<div align="center">
  <img src="./assets/logo.png" width="200" />
  <p><strong><em>KV cache on the wings of Pegasus.</em></strong></p>

  [![CI](https://github.com/novitalabs/pegaflow/actions/workflows/ci.yml/badge.svg)](https://github.com/novitalabs/pegaflow/actions/workflows/ci.yml)
  [![PyPI](https://img.shields.io/pypi/v/pegaflow-llm)](https://pypi.org/project/pegaflow-llm/)
  [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
</div>

**PegaFlow is a high-performance KV cache storage engine for LLM inference.** Offload KV cache from GPU to host memory or SSD, and share it across nodes via RDMA.

- **Decoupled from inference lifecycle** — runs as an independent sidecar; KV cache survives engine restarts, scales independently, and is shared across instances
- **Topology-aware, PCIe-saturating transfers** — NUMA-aware pinned memory + layer-wise DMA to maximize hardware bandwidth
- **GIL-free Rust core** — zero Python overhead on the hot path; your inference engine keeps its threads
- **Production-ready observability** — built-in Prometheus metrics and OTLP export, not an afterthought
- **Pluggable** — works with vLLM as a drop-in KV connector

## Research identity and ownership

**TailGuard** is the current research topic carried by this repository:
tail-predictable host-memory pooling for disaggregated LLM serving. PegaFlow
remains the software, system, and repository name.

The first opt-in demand remote-read admission path is documented in
[TailGuard in PegaFlow](docs/tailguard.md). The former standalone TailGuard
repository remains an experiment archive, not an active runtime dependency.

Chen Yanbo (`@cybber695`) is the current topic owner and executor. Chen Zijia's
(`@mynameisczj`) earlier contributions remain part of the Git and paper-evidence
history, but he is not a current owner or executor.

### Contribution provenance (verified 2026-11-13)

The current topic owner is distinct from the authors of the software and
experiments below. PR submitters and Git commit authors are listed separately
where they differ; the original Git authorship and license notices remain
authoritative.

| Component or evidence | Verified attribution and fixed references |
| --- | --- |
| Upstream storage/transfer system and vLLM connector foundation | [Novita Labs PegaFlow](https://github.com/novitalabs/pegaflow); retain upstream and third-party license/copyright notices. This table does not claim a newly verified exact upstream import anchor. |
| Initial Ascend backend, device abstraction, NPU NUMA and IPC/transfer support | Chen Zijia (`mynameisczj`): [PR #1](https://github.com/vLLM-HUST/pegaflow-hust/pull/1), merge `1f24ff18dda66df846dd8656ae6906704e48a39f`; NUMA/pinned-memory follow-up [PR #2](https://github.com/vLLM-HUST/pegaflow-hust/pull/2), merge `f81a12447d403f6e70dd1b48ab452b9d8bcd0a1a`. |
| Qwen3.5 cache-group recovery, packaging and September Frontier evidence | [PR #30](https://github.com/vLLM-HUST/pegaflow-hust/pull/30), submitted by `ShuhaoZhangTony`, includes earlier connector/cache-group commits authored by `mynameisczj` and recovery/packaging/evidence commits authored as `Codex`. The recorded serving revision is `cd64ecc283ff856a44437a9a25659929ef3a0653`; the evidence addition is `e14d905fe691d4dddbbe06f21cd67e9079683956`. These records do not by themselves identify the human operator of every measurement. |
| Current TP query/rank acknowledgement and sparse hybrid checkpoint recovery | Zhang Shengxiang (`zhangshengxiang682`): [PR #34](https://github.com/vLLM-HUST/pegaflow-hust/pull/34), merge `06ccdc8e950d087b961066304eb61aa0a555771b`; [PR #36](https://github.com/vLLM-HUST/pegaflow-hust/pull/36), merge `f3cfb1904d967a00780b63a370c15e6c274fc396`. |
| November 13 sparse-device compatibility patch and interrupted rerun | Submitted by `cybber695` with Codex assistance against `2e4cd2e9a244f7aefd732a442f9662a2acc88049`. The NUMA patch permits startup with physical devices 0/7 mapped to logical 0/1. The rerun stopped at an unresolved output-repeatability check and later lost its workspace; it supplies no new 900-second throughput comparison or performance claim. |

Public experiment configurations, diagnostic extracts, raw-data references and
results belong in the
[`vllm-hust-benchmark` evidence repository](https://github.com/vLLM-HUST/vllm-hust-benchmark/tree/main/reports).
The November 17 submission is tracked by
[benchmark #664](https://github.com/vLLM-HUST/vllm-hust-benchmark/issues/664)
and [PegaFlow #18](https://github.com/vLLM-HUST/pegaflow-hust/issues/18).
Historical exploratory records and failed runs retain their classifications;
this provenance update does not admit them as new formal evidence.

## News

- **2026-05-18** — [vLLM x Novita AI: PegaFlow for Production-Grade External KV Cache](https://vllm.ai/blog/2026-05-18-pegaflow), a joint blog post with the vLLM team.

## Architecture

<div align="center">
  <img src="./assets/arch.svg" alt="PegaFlow architecture" />
</div>

## Framework Integration

| Framework | Status | Link |
|-----------|--------|------|
| vLLM | ✅ Ready | [Quick Start](#3-launch-your-inference-engine) |

## Quick Start

### 1. Install

For this repository's HUST Ascend branch, build from source:

```bash
cd python
uv run maturin develop -r --no-default-features --features ascend
```

The published `pegaflow-llm` and `pegaflow-llm-cu13` packages belong to the
[upstream Novita project](https://github.com/novitalabs/pegaflow) and target
CUDA. The HUST package is named `pegaflow-llm-npu` in `python/pyproject.toml`,
but is not currently published to PyPI.

### 2. Start PegaFlow Server

```bash
pegaflow-server
```

### 3. Launch your inference engine

**vLLM:**

```bash
vllm serve Qwen/Qwen3-0.6B \
  --kv-transfer-config '{"kv_connector": "PegaKVConnector", "kv_role": "kv_both", "kv_connector_module_path": "pegaflow.connector"}'
```

> For full server options, multi-node setup, and advanced configuration, see [Server Configuration](./docs/server.md).

## Development

### Build from source

```bash
export PYO3_PYTHON=$(which python)
export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH

cargo run -r -p pegaflow-server # start server
cd python && maturin develop -r # build Python bindings
```

The default source build targets CUDA 12.8. If your environment uses CUDA 13,
disable the default CUDA feature and enable `cuda-13` explicitly:

```bash
cargo run -r -p pegaflow-server --no-default-features --features cuda-13
cd python && uv run maturin develop -r --no-default-features --features cuda-13
./scripts/build-wheel.sh --release --no-default-features --features cuda-13
```

For the HUST Ascend path, disable the default CUDA/RDMA features and select
`ascend` explicitly:

```bash
cargo run -r -p pegaflow-server --no-default-features --features ascend
cd python && uv run maturin develop -r --no-default-features --features ascend
```

We use [Conventional Commits](https://www.conventionalcommits.org/) — run `cz c` for an interactive commit prompt.

## Benchmarks

### Upstream CUDA Reference Benchmark

These H800 numbers are inherited from the upstream Novita project; they are
not HUST Ascend measurements. Configuration: Llama-3.1-8B, 8 prompts,
10K-token prefill, 1-token decode, 4.0 req/s.

| Configuration   | TTFT mean (ms) | TTFT p99 (ms) |
| --------------- | -------------- | ------------- |
| PegaFlow (Cold) | 572.5          | 1113.7        |
| PegaFlow (Warm) | 61.5           | 77.0          |

In that upstream CUDA benchmark, the warm-start path achieves **~9x faster
TTFT** compared with cold-start.

### HUST Ascend Evidence Status

The checked-in `results/perf-*` and `results/trace-audit` artifacts cover the
current single-node Ascend evaluation path. They do not establish a formal
cross-node RDMA or SSD-cache result, nor a CUDA-versus-Ascend comparison.
Treat the RDMA, SSD, and multi-node documentation below as implementation and
configuration scope until matching HUST experiment artifacts are published.

## Issue23 / Tailguard Research Handoff

The [research handoff](./experiments/issue23_handoff/README.md) records the
retained 2P2D policy versions, paired measurements, endpoint timing evidence,
mathematical model and a runnable causal CPU screening experiment. These are
small exposed development replays, not a general production-performance claim.
The newest native-cache comparison remains a candidate pending dual-node real
validation. Existing release behavior is unchanged by the isolated overlay.

## Documentation

- [Server Configuration](./docs/server.md) — full CLI options, SSD cache, multi-node setup
- [Python Package](./python/README.md) — Python bindings and vLLM connector configuration
- [P2P KV Cache Sharing](./docs/p2p.md) — cross-node RDMA setup, tuning, and troubleshooting
- [P/D Router](./docs/pd.md) — prefill/decode disaggregation
- [vLLM I/O Patch](./docs/vllm-patch.md) — optional patch for better transfer throughput
- [Metrics](./docs/metrics.md) — Prometheus and OTLP metrics reference
- [Goals & Non-Goals](./docs/goals.md) — project scope and design philosophy
