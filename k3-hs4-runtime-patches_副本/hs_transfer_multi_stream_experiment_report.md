# HiddenState 跨机传输实验报告：单 Producer + 4 Writer Threads

## 1. 实验目标
1. 将 benchmark 的 producer 改成 **一个 producer 进程 + 4 个 writer threads**，使其更接近 vLLM 常驻推理进程的实际形态。
2. 在 32 个 consumer 进程同时读 hidden state 的双机场景下，验证 Mooncake 的可用性与稳定性。
3. 在同样的 32-rank 规模下，对比 Mooncake 与共享盘 file backend 的性能。
4. 如果 Mooncake 仍然不稳定，分析根因并说明修复方案。

## 2. 测试拓扑
- Producer: `sy6` / `10.30.12.249`
  - 1 个 producer 进程
  - 内部 4 个 writer threads
  - 生成 32 个 hidden-state shards
  - `seq_len=4096`
- Consumer:
  - `sy7` / `10.30.13.117`: 16 个进程
  - `sy8` / `10.30.15.110`: 16 个进程
  - 两机合计 32 个独立 consumer 进程
- 每个 shard 大小：`251691008B`，约 `0.234GiB`
- 32 个 shard 总大小：`8054112256B`，约 `7.49GiB`

## 3. 本次 benchmark 修改

### 3.1 Producer 形态
`multi_transfer_benchmark.py` 中的 producer 现在是：

- 只拉起 **1 个 producer 进程**；
- 在进程内部使用：
  ```python
  ThreadPoolExecutor(max_workers=4, thread_name_prefix="mooncake-writer")
  ```
  对 file backend 使用：
  ```python
  ThreadPoolExecutor(max_workers=4, thread_name_prefix="file-writer")
  ```
- 4 个线程并发调用真实的 Mooncake `put`，或真实的共享盘写入路径。

也就是说，本次测试不再是“多个 producer 进程各自写一个 shard”，而是：

```text
1 producer process
└── 4 writer threads
    └── 32 objects / shards
```

### 3.2 Producer 生命周期
新增参数：

```text
--producer-hold-seconds
```

Mooncake 测试中使用 `300` 秒，用于模拟真实 vLLM 服务中 producer 常驻，而不是写完马上退出。

## 4. Mooncake master 配置

显式启动参数为：

```bash
mooncake_master \
  --port 50054 \
  --rpc_thread_num 128 \
  --default_kv_lease_ttl 600000
```

即：

- RPC worker 数量：`128`
- object lease TTL：`600000ms`

这不是默认值。

## 5. 共享盘 baseline

Run ID:

```text
t4file4096-32p-threads4
```

结果：

| Metric | Value |
|---|---:|
| Stability | `32/32` |
| Producer avg | `446.22ms` |
| Consumer avg | `1954.225ms` |
| Consumer p50 | `1939.15ms` |
| Data e2e | `2400.445ms` |
| Aggregate consumer bandwidth | `3.073GiB/s` |

分机器结果：

| Node | Consumer count | Avg | p50 | Max |
|---|---:|---:|---:|---:|
| `sy7` | 16 | `2404.606ms` | `2424.273ms` | `2441.011ms` |
| `sy8` | 16 | `1503.844ms` | `1511.626ms` | `1560.901ms` |

## 6. Mooncake 三次复测

三次都是同一配置：

- 1 producer process
- 4 writer threads
- 32 consumers
- `rpc_thread_num=128`
- `default_kv_lease_ttl=600000ms`
- `producer_hold_seconds=300`

| Run ID | Stability | Producer avg | Consumer avg | Consumer p50 | Data e2e | Aggregate bandwidth |
|---|---:|---:|---:|---:|---:|---:|
| `t4mc4096-32p-lease600-threads128` | `32/32` | `153.496ms` | `171.167ms` | `96.297ms` | `324.663ms` | `12.888GiB/s` |
| `t4mc4096-32p-threads128-r2` | `32/32` | `169.723ms` | `100.997ms` | `95.8ms` | `270.72ms` | `42.721GiB/s` |
| `t4mc4096-32p-threads128-r3` | `32/32` | `151.79ms` | `197.97ms` | `100.778ms` | `349.761ms` | `9.842GiB/s` |
| **Average** | `32/32` | **`158.336ms`** | **`156.711ms`** | **`97.625ms`** | **`315.048ms`** | **`21.817GiB/s`** |

分机器结果：

| Run ID | sy7 avg | sy8 avg |
|---|---:|---:|
| `t4mc4096-32p-lease600-threads128` | `100.322ms` | `242.012ms` |
| `t4mc4096-32p-threads128-r2` | `108.403ms` | `93.591ms` |
| `t4mc4096-32p-threads128-r3` | `291.907ms` | `104.034ms` |

这说明：

1. 三次测试均完整成功；
2. 没有固定某一台机器总是慢；
3. 出现的长尾更接近于临时共享链路拥塞或 ADXL path conflict，而不是某台机器完全损坏。

## 7. 性能对比

| Metric | File | Mooncake avg | Mooncake speedup |
|---|---:|---:|---:|
| Producer avg | `446.22ms` | `158.336ms` | `~2.82×` |
| Consumer avg | `1954.225ms` | `156.711ms` | `~12.47×` |
| Consumer p50 | `1939.15ms` | `97.625ms` | `~19.87×` |
| Data e2e | `2400.445ms` | `315.048ms` | `~7.62×` |
| Aggregate bandwidth | `3.073GiB/s` | `21.817GiB/s` | `~7.10×` |

三次 Mooncake run 的 `data_e2e_ms` 分别为：

- `270.72ms`
- `324.663ms`
- `349.761ms`

与共享盘对比：

- Best: `~8.87×`
- Average: `~7.62×`
- Worst: `~6.86×`

结论：

- 单 producer + 4 writer threads 形态下，Mooncake 仍然明显更快；
- 32-rank 并发下，Mooncake 性能优势仍然成立。

## 8. Mooncake 稳定性根因分析

## 8.1 之前的失败模式
旧的 32-rank run 曾经出现：

- `23/32`
- `25/32`
- `24/32`

失败 consumer 的共同特征是：

- producer 侧没有传输错误；
- consumer 也不是“读到一半 timeout”；
- 直接查 master 时，对应 object 的 `is_exist()` 返回 false；
- master log 中可以看到 `client_expired`。

所以问题不是：

```text
Mooncake get 很慢
```

而是：

```text
Key/object 在 master metadata 先消失了
```

## 8.2 Mooncake master 默认值

Mooncake master help 中默认配置为：

```text
-max_threads          default: 16
-rpc_thread_num       default: 0
-default-kv-lease-ttl default: "10000"
```

含义是：

- 如果没有显式设置 `rpc_thread_num`，master 只有 `16` 个实际 RPC 处理线程；
- 默认 object lease TTL 是 `10000ms`，即 10 秒。

## 8.3 为什么 32 rank 容易丢 object
1. 每次测试会同时启动 32 个 consumer client。
2. consumer 在真正执行 `get` 之前，还需要走：
   - `MooncakeHiddenStatesStore.setup()`
   - 注册本地 host memory buffer
   - P2P handshake
   - ADXL engine 初始化
   - 与 master 建立会话
3. 默认 master 只有 16 个 RPC 线程，不足以让 32 个 client 的 setup 请求顺畅并行。
4. producer object 在 consumer setup 完成前就已经写完。
5. 默认 object TTL 只有 10 秒。
6. 如果部分 consumer setup 或等待 ready 的窗口超过 TTL，master 的 metadata cleanup 就可能把 key 移除。
7. 后续 consumer 再去做 `get` 或 `is_exist`，就会得到 object not found。
8. master 中还会看到 `client_expired`，进一步说明这个路径受 session/TTL 管理影响。

因此之前 32-rank 失败的合理解释是：

```text
metadata service 并发和 object lease 配置不足，
而不是 Mooncake 数据面或 consumer 解码逻辑错误。
```

## 8.4 为什么现在稳定

当前显式配置解决了上述两个短板：

1. `rpc_thread_num=128`
   - 大于 32 个 consumer，加上 producer、keepalive 和 handshake 的额外请求量，master 已经不会成为瓶颈。
2. `default_kv_lease_ttl=600000`
   - TTL 从 10 秒提升到 600 秒，远大于测试中的 setup + ready + get 窗口。
3. `producer_hold_seconds=300`
   - 在 benchmark 中模拟真实 vLLM 常驻 producer；
   - 真实 vLLM 服务本来就该是这个状态；
   - 因此它不是额外 hack，而是把 benchmark 调成更接近真实系统。

结果：

```text
3 次 32-rank Mooncake 全部成功
```

因此当前修复方向是：

```text
producer/client 保持常驻 + master 提供足够并发 + object TTL 足够长
```

而不是修改 Mooncake consumer 的读取逻辑。

## 9. Mooncake 的剩余缺点

虽然 Mooncake 已经稳定完成 32/32，但仍有三个缺点。

1. **长尾仍明显**
   - p50 只有 `~97ms`
   - 但 run 1 和 run 3 中出现了 `580ms` 级别的 tail
2. **每个 consumer 都有较大 local buffer**
   - 当前测试使用 `local-buffer-gib=8`
   - 16 个 consumer 就会接近 `128GiB` 的 host memory 需求
3. **仍然是 object-level，不是 streaming**
   - consumer 仍必须等整个 object ready 后才能读；
   - 这和 file backend 类似，不能部分生成部分训练。

这不改写结论，但会影响大规模部署的资源规划和长尾优化。

## 10. 最终结论

1. **单 producer + 4 writer threads 下，Mooncake 可用。**
2. **32-rank 双机场景连续 3 次全部成功，没有再出现 key 丢失。**
3. **Mooncake 仍然显著快于共享盘：**
   - Data e2e 快 `~7.62×`
   - Consumer avg 快 `~12.47×`
   - Consumer p50 快 `~19.87×`
4. **之前 32-rank 的不稳定更可能来自 Mooncake master 默认配置，而不是 producer 线程模型。**
5. **生产环境必须显式设置：**
   ```text
   rpc_thread_num=128
   default_kv_lease_ttl=600000
   ```
6. **对于更大规模训练并发，需要重新评估 master 容量和 object lease，而不是简单地沿用本实验参数。**

## 11. 结果与日志路径
通用根目录:

```text
/a3_inference/itask/workdir/wjf02357757/spec_code/hs_transfer_exp_multi
```

目录结构：

- `results/`
- `logs/`
- `scripts/`
- `patches/`

本地 benchmark:

```text
/Users/huawei/multi_transfer_benchmark.py
```

远端 benchmark:

```text
/a3_inference/itask/workdir/wjf02357757/spec_code/hs_transfer_exp_multi/scripts/threads4/multi_transfer_benchmark.py
```

Mooncake patch:

```text
/Users/huawei/speculators_mooncake_put_get.patch
```

本次 Mooncake runs:

```text
t4mc4096-32p-lease600-threads128
t4mc4096-32p-threads128-r2
t4mc4096-32p-threads128-r3
```

本次 file baseline:

```text
t4file4096-32p-threads4
```

## 12. 64k 长度复测（1 producer + 4 writer threads）

这一轮把 `seq_len` 从 `4096` 提高到 `65536`，继续使用：

```text
1 producer process
└── 4 writer threads
```

目标是确认：

1. 64k object 也能在单 producer + 4 writer threads 下稳定跑通；
2. Mooncake 在这个更长序列上是否仍然快于共享盘；
3. 是否需要调整 Mooncake 的 buffer 配置。

### 12.1 配置

拓扑仍是：

- Producer: `sy6`
- Consumers:
  - `sy7` 16 进程
  - `sy8` 16 进程
- 总 consumer 数：`32`
- 每个 shard 大小：`4027056128B`，约 `3.75GiB`

Mooncake master 配置保持：

```text
rpc_thread_num=128
default_kv_lease_ttl=600000
```

但这次 buffer 不能再用统一 `8GiB`。

### 12.2 64k 下必须调整 buffer

因为每个 hidden-state object 已经是约 `3.75GiB`，4 个 writer threads 同时 `put` 时，至少需要：

```text
4 × 3.75GiB ≈ 15GiB
```

再加上 Python serialization 和 Mooncake staging buffer 开销，`8GiB` 的 producer buffer 会直接失败。

所以这轮实际采用：

```text
Producer:
  local_buffer_gib = 32

Consumer:
  local_buffer_gib = 8
```

即在同一个 benchmark 里，producer 和 consumer 使用不同的 local buffer 配置：

- Producer 需要较大 buffer，因为 4 个线程同时写 4 个大 object；
- Consumer 每次只读一个 `3.75GiB` object，`8GiB` 已经足够。

最重要的是，**不能把 producer 和 consumer 简单地写成同一个 buffer 大小**。

### 12.3 Mooncake 64k 结果

```text
Run ID: t64mc65536-32p-threads128-prodbuf32-r3
```

| Metric | Value |
|---|---:|
| Stability | `32/32` |
| Producer avg | `2893.509ms` |
| Consumer avg | `1497.699ms` |
| Consumer p50 | `1506.753ms` |
| Consumer max | `1953.387ms` |
| Data e2e | `4391.208ms` |
| Aggregate consumer bandwidth | `61.44GiB/s` |

分机器结果：

| Node | Consumer count | Avg | p50 | Max |
|---|---:|---:|---:|---:|
| `sy7` | 16 | `1464.781ms` | `1460.438ms` | `1938.733ms` |
| `sy8` | 16 | `1530.617ms` | `1665.602ms` | `1953.387ms` |

### 12.4 File backend 64k 结果

```text
Run ID: t64file65536-32p-threads4-r1
```

| Metric | Value |
|---|---:|
| Stability | `32/32` |
| Producer avg | `6311.144ms` |
| Consumer avg | `32868.264ms` |
| Consumer p50 | `32808.365ms` |
| Consumer max | `33515.803ms` |
| Data e2e | `39179.409ms` |
| Aggregate consumer bandwidth | `3.581GiB/s` |

分机器结果：

| Node | Consumer count | Avg | p50 | Max |
|---|---:|---:|---:|---:|
| `sy7` | 16 | `32305.336ms` | `32339.643ms` | `32379.841ms` |
| `sy8` | 16 | `33431.192ms` | `33465.836ms` | `33515.803ms` |

### 12.5 64k 下对比

| Metric | File | Mooncake | Mooncake speedup |
|---|---:|---:|---:|
| Producer avg | `6311.144ms` | `2893.509ms` | **`~2.18×`** |
| Consumer avg | `32868.264ms` | `1497.699ms` | **`~21.95×`** |
| Consumer p50 | `32808.365ms` | `1506.753ms` | **`~21.79×`** |
| Data e2e | `39179.409ms` | `4391.208ms` | **`~8.92×`** |
| Aggregate bandwidth | `3.581GiB/s` | `61.44GiB/s` | **`~17.16×`** |

64k 下 Mooncake 仍然明显快于 file backend。

### 12.6 64k 对 4k 的趋势

| seq_len | File e2e | Mooncake e2e | Mooncake speedup |
|---:|---:|---:|---:|
| `4k` | `2400.445ms` | `315.048ms` | `~7.62×` |
| `64k` | `39179.409ms` | `4391.208ms` | `~8.92×` |

可以看到：

1. 两种方案都不是完全线性增长；
2. 64k 时 Mooncake 的相对优势没有消失，反而略高于 4k；
3. 在 `4k` 到 `64k` 之间，没有看到 file backend 会反超 Mooncake 的性能边界。

### 12.7 这轮的新结论

1. **64k 可以稳定跑通 Mooncake**，条件是 producer 使用更大 local buffer。
2. **单 producer + 4 writer threads 在 64k 下是成立的**，但 producer buffer 必须允许 4 个 `3.75GiB` 级 object 同时进入 staging。
3. **Consumer buffer 不需要同步放大**：
   - 每个consumer 只读一个 object
   - `8GiB` 已足够
   - Consumer 统一用 `32GiB` 反而会引入额外 setup 压力
4. **file backend 不需要 producer buffer**，因为它直接写共享盘。
5. **在 `4k` 到 `64k` 范围内，未观察到 file backend 的性能反超点**。
6. **Mooncake 的主要代价不在速度，而在配置和资源**：
   - 大 object 时 producer local buffer 需要放大
   - Mooncake master 需要足够 worker 和 lease TTL
   - 这比 file backend 的“只要挂共享盘”复杂。

