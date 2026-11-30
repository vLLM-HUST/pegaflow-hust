# TailGuard 在 100 集群的宿主 RDMA 和 2P2D 分档实验

2026-11-30。记录 [TailGuard #23](https://github.com/vLLM-HUST/pegaflow-hust/issues/23) 的宿主路径资格、上轮 2P2D 初测和本轮按实测容量设置的负载阶梯。主机按 P（prefill）和 D（decode）标记，服务在每台宿主各运行两个独立实例。 [历史 2P2D 结果](issue23-2p2d-rate-results-20261016.md)

## 宿主 READ 与双 rank 资格

曾使用 `mlx5_2` 的 RoCEv1 GID 0。控制握手和本地 QP 状态通过后，2 MiB READ 仍出现重试耗尽，接收计数无增量。另一个节点对上的双向 scoped IPv6 测试也未在对端看到邻居请求。转发故障点尚未定位。

在 HNS 备用路径，固定节点和 QP 掩码，镜像内的 rdma-core 50.0-44 在 INIT 返回 `EOPNOTSUPP`，隔离加载与宿主 openEuler 22.03 匹配的 35.1-2 后通过。PegaFlow 的 RC 创建还需要 HNS 在非空接收队列时设置 `max_recv_sge=1`。保持发送队列深度 128 和双方 READ credit 16，独立程序在 `hns_0` port 1、RoCEv2 GID 3/3 上完成 4 KiB 逐字节验证，两个可用节点对均通过。这套隔离构建用于后续测量。 [宿主与组件收据](../../results/issue23/20261130-tailguard-100/prior-host-and-component.json)

原生跨机 TP1 两条各通过 2 MiB 验证。真实 Qwen KV 的双 rank 资格两条各实读、安装并验证 7 MiB，重组后用单卡模型核对续写，8/8 个 greedy token 一致。1P1D 组件四格完成三次生命周期，24/24 条恢复和 48/48 份 rank 分片通过，背景 240.91–241.63 Mbit/s。 [宿主与组件收据](../../results/issue23/20261130-tailguard-100/prior-host-and-component.json)

## 约 241 Mbit/s 的 2P2D 服务初测

Qwen2.5-7B-Instruct BF16，四个独立的 TP1/PP1 PegaFlow engine 和 vLLM 实例。两轮独立启停，第二轮反序。每格 8 条，32/32 条命中 128-token 远端前缀，各经指定 P 实例实读 7 MiB，输出 token 哈希匹配。16/16 条开背景请求覆盖了从 D 提交到末 token 的窗口。正式测量前移除 P 端会关闭常规目录发布的 Issue #23 实验开关，D 端保留观测路径，未激活冻结计划。 [初测逐请求收据](../../results/issue23/20261130-tailguard-100/prior-2p2d-service.json)

| 后台 RDMA | D 端解码压力 | D 端 TTFT p50（ms） | 相邻 token 间隔 p50（ms） |
| --- | --- | ---: | ---: |
| 关 | 关 | 89.59 | 13.79 |
| 开 | 关 | 89.87 | 13.78 |
| 关 | 开 | 123.17 | 14.11 |
| 开 | 开 | 118.84 | 14.10 |

初测的背景 READ 在 240.35–241.45 Mbit/s。打开 D 端解码压力，两轮 TTFT 均增加。固定 D 端状态时，后台 READ 引入的增量在两轮方向不同。

## HNS 实测可用带宽

网口协商 10 Gbit/s。服务启动前，以与前景相同方向从 P 的宿主内存读取至 D，在同一 `hns_0` / RoCEv2 路径用三个独立约 1.25 s 窗口测有效载荷。每条 READ 都成功完成并通过字节校验。三组都达到约 9.22 Gbit/s，稳态 20 ms 切片的中位速率为 9.226–9.228 Gbit/s。后续档位以 **9.22 Gbit/s 的实测短窗容量**为分母。 [带宽校准与剂量登记](../../results/issue23/20261130-tailguard-100/hns-link-calibration.json)

| 每次 READ | 最大在途 READ | 成功 CQ | 有效载荷（Gbit/s） |
| --- | ---: | ---: | ---: |
| 64 KiB | 8 | 21,991 | 9.2207 |
| 256 KiB | 16 | 5,513 | 9.2225 |
| 1 MiB | 24 | 1,398 | 9.2209 |

正式前景开始前冻结三个档，目标为实测容量约 35%、65%、90%，目标实际速率为 3.232、6.000、8.304 Gbit/s，资格容差 ±5%。各档独立短窗口实测为 3.220、5.978、8.702 Gbit/s。最高档首次校准为 7.886 Gbit/s，低于资格区间，随即在前景测量前调整 pacing 并重校。正式档均使用 256 KiB READ、同一 QP 深度和 CPU 亲和设置，每路最多 1.5 GiB 和 2.5 s。 [校准的成功与未通过窗口](../../results/issue23/20261130-tailguard-100/hns-link-calibration.json)

## 同一批请求的三档 2P2D 四格复测

沿用同一 Qwen2.5-7B-Instruct BF16 权重、四条路由和冻结 token IDs。每一档在每次独立启动中都实测四格，零背景的两格也重新跑。B 次同时反转档位与格顺序。四条前景输入为 194、195、201、194 tokens，P 端生成 1 token 并完成缓存发布，D 端生成 16 tokens。D 端加压使用同一实例上的 224-token 固定生成请求。各格背景开启者用 20 ms 原生 READ CQ 采样核对实际压力。 [冻结请求](../../results/issue23/20261130-tailguard-100/frozen-public-qwen25.jsonl) · [模型、软件和预算](../../results/issue23/20261130-tailguard-100/graded-provenance.json)

96 个正式请求都由指定 P engine 实读、安装 7 MiB（128 tokens），同路由输出 token 哈希均一致，全部输出为 16 个单 token SSE 事件。A 次第一档有一次背景准备失败，发生在提交到 D 之前。保留失败与原请求 ID，用同条件新 salt 补齐该槽。开背景的 48 条均覆盖从 D 提交到末 token 的窗口，整窗速率和窗内采样中位数均过预注册 ±5% 门槛，共验证 16,270,491,648 B 和 62,067 个 READ CQ。 [前景逐请求记录](../../results/issue23/20261130-tailguard-100/graded-foreground.jsonl) · [背景窗口记录](../../results/issue23/20261130-tailguard-100/graded-background.jsonl) · [原生 CQ 与复算包](../../results/issue23/20261130-tailguard-100/background-cq-evidence.zip)

表中 A / B 分开报告。每轮在同档、同 D 状态下按四条路由计算「开后台 − 关后台」的配对中位差。TTFT 从 D 的本地 HTTP 提交计至首 token SSE 到达。生成间隔用每条请求的相邻单 token SSE 间隔中位数做配对。两轮变化同向且各自超过零背景对照波动时，记为可辨变化。对照波动按每轮每路由在三档零背景中的极差取路由中位数。D 端无额外解码压力时，TTFT 对照波动 A / B 为 3.18 / 1.86 ms，有解码压力时为 6.64 / 11.59 ms。 [配对差与对照波动](../../results/issue23/20261130-tailguard-100/graded-summary.json)

| 整窗实测速率（Gbit/s） | D 端解码压力 | 配对 ΔTTFT A / B（ms） | 配对 Δ生成间隔 A / B（ms） |
| --- | --- | ---: | ---: |
| 3.171–3.216 | 关 | +2.76 / +3.07 | −0.028 / +0.024 |
| 3.171–3.216 | 开 | +17.11 / +19.47 | −0.026 / +0.077 |
| 5.967–5.977 | 关 | +2.52 / +4.26 | −0.021 / +0.051 |
| 5.967–5.977 | 开 | +16.14 / +12.89 | +0.068 / +0.004 |
| 8.619–8.643 | 关 | +4.43 / +5.53 | −0.032 / −0.010 |
| 8.619–8.643 | 开 | +24.68 / +8.40 | +0.079 / −0.032 |

- **D 端已有解码压力。** 最低测试档约 3.21 Gbit/s 即有可辨的 TTFT 上升，A / B 为 +17.11 / +19.47 ms。约 5.97 Gbit/s 同样通过。最高档仍为正，B 次 +8.40 ms 落在该轮零背景波动内，三档增量没有单调递增。
- **D 端无额外解码压力。** 三档的两轮 TTFT 点估计均为正，约 8.63 Gbit/s 才同时超过各自零背景波动，该档为 +4.43 / +5.53 ms。
- **生成间隔。** 各档各轮的配对中位差绝对值都低于 0.08 ms，未在这三档测到两轮均超过对照波动的变化。PegaFlow 内部 fetch 从最低档起的配对增量约为 3 ms。D 端加压时的更大 TTFT 变化还包含其它接收端阶段。 [测量值与逐路由证据](../../results/issue23/20261130-tailguard-100/graded-summary.json)

正式实验期间只向对端 IPv4 开放运行时控制规则，全部规则于 15:17:41（UTC+8）回读撤销。15:18:04 复查两端实验监听、服务进程、压力进程和挂载归零，四张卡空闲且设备锁可重新取得。 [清理回执摘要](../../results/issue23/20261130-tailguard-100/graded-summary.json)
