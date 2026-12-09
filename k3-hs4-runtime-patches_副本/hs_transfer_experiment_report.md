# Hidden states 跨服务器传输对比实验报告

## 实验目标

在 `dspark-training-sy6` 与 `dspark-training-sy7` 之间，对两种
hidden states 跨服务器传输方式做轻量压测：

1. 共享盘方式：推理侧把 [tensor] 写到共享盘上的 `.safetensors` 文件，
   训练侧从共享盘读取。
2. Mooncake 方式：推理侧把同一批数据写入 Mooncake 对象，训练侧通过
   Mooncake client 读取。

重点回答三件事：

- 当前 Mooncake 方案是否可用；
- 若可用，哪一种在整体链路上更快；
- 在 4k、8k、16k、32k、64k、128k 长度下，是否存在长度相关的优势边界。

## 环境与配置

- 节点：`dspark-training-sy6` (`10.30.12.249`)、
  `dspark-training-sy7` (`10.30.13.117`)
- 序列长度：`4096, 8192, 16384, 32768, 65536, 131072`
- Hidden states 形状：`[seq_len, 5, 6144]`，`bfloat16`
- 额外负载：`token_ids`，`int64`
- 共享盘后端：`safetensors` 文件
- Mooncake 后端：`mooncake.store.MooncakeDistributedStore`
- Mooncake 参数：`protocol=ascend`、`HCCL_INTRA_ROCE_ENABLE=1`、
  使用 `{seq_len, 5, 6144}` 的全局段和本地缓冲按序进程调
  `global-segment-gib` 与 `local-buffer-gib`

## 结论 1：当前 Mooncake 方案本身不可直接用

在当前仓库原始 `put_from/get_into` 路径下：

- 单次 `put_from` 在生产侧可以返回成功；
- 训练侧 `is_exist/get` 找不到同一个 key；
- 跨节点传输通不了，表现为超时或 `-800`。

也就是说，仓库里的 Mooncake `put_from/get_into` 实现在这套
Ascend 环境里有跨节点一致性问题，尚未形成稳定的端到端传输通道。

## 结论 2：借用 PR #3 的思路后，Mooncake 可用

PR #3 提供的思路等价于：

- 不走 `put_from/get_into`；
- 改为把 safetensors 字节整体写入 Mooncake (`store.put`)；
- 训练侧整体读取 (`store.get`) 后再反序列化。

这套办法能稳定跨节点传输，`4096 → 131072` 的样本全部成功。

## PR #3 与当前可用路径的关系

当前仓库的原始 Mooncake 路径是：

```text
pack bytes into registered buffer
  -> put_from(ptr, size)
  -> is_exist/get_size
  -> get_into(ptr, size)
```

它是低层裸指针路径，依赖 ADXL/ACL 设备上下文、buffer 注册生命周期、
精确对象大小和跨节点数据面连接。在这套 Ascend 环境里，该路径暴露出两类失败：

- `put_from` 直接失败，例如 HCCS/ADXL channel 建立失败后返回 `-800`；
- 生产侧 `put_from` 返回成功，但另一节点 `is_exist/get_into` 找不到同一个
  key，表现为超时或数据不可见。

PR #3 的核心思想不是单纯“换个接口”，而是把 Ascend 环境下三个关键问题限制住：

1. **传输协议与设备绑定**
   `--mooncake-protocol` 新增 `ascend`；NPU wheel 不能按原 GPU 路径走 `tcp`。
2. **进程/线程模型**
   Ascend 训练侧不再让 PyTorch DataLoader spawn 多个进程、每个进程各建一套
   ADXL client，而是每 rank 保留一个 in-process client，用线程池做 HTTP/取数并发。
   Mooncake RPC 用锁串行，因为 ADXL client 未承诺线程安全。
3. **内存与 API 兼容**
   训练侧使用更小的 consumer segment/local buffer，减少多 client 下的注册压力；
   `setup()` 显式检查返回码；无 `batch_remove` 时逐个 `remove`；还处理了
   model id 路径尾部斜杠差异。

本实验没有把 PR #3 原样合入。而是借用了它的稳定对象语义，把当前低层
`put_from/get_into` benchmark monkeypatch 为：

```text
safetensors bytes
  -> store.put(handle, bytes)
  -> store.get(handle)
  -> load bytes
```

这条高层对象路径避开了手工 `register_buffer`、裸指针大小和生命周期管理，
由 Mooncake client 自己处理 bytes 和对象元数据，因此在 4k–128k 跨节点实验中
全部成功。

优点是稳定、简单、兼容 CANN build；缺点是相比理论上的零拷贝裸指针路径
多出 safetensors 序列化、bytes 拷贝和临时文件反序列化，内存峰值更高，
而且仍是一样本一对象，不支持流式读取。若要产品化，应在保留 PR #3 环境/进程
修复的基础上，再减少对象 API 的额外拷贝。

## 性能结果

表中所有时间为单次实验值；`raw` 目录中保留了原始 JSONL 记录。

| 序列长度 | 负载大小 | 共享盘纯 I/O | 共享盘端到端 | Mooncake put+get |
|---|---:|---:|---:|---:|
| 4096 | 243 MB | 171.9 ms | 6.214 s | 420.9 ms |
| 8192 | 486 MB | 327.8 ms | 63.595 s | 869.0 ms |
| 16384 | 972 MB | 610.6 ms | 14.007 s | 1.702 s |
| 32768 | 1.91 GB | 1.146 s | 15.812 s | 3.344 s |
| 65536 | 4.01 GB | 2.444 s | 18.282 s | 5.353 s |
| 131072 | 8.05 GB | 4.677 s | 20.152 s | 10.560 s |

三点解释：

1. `共享盘纯 I/O` 只看 `save_file` + `load_file` 本身，不含远端可见性等待。
2. `共享盘端到端` 包含从写入开始到另一侧真正能读到为止的时间，是实际跨节点传输链路。
3. `Mooncake put+get` 剥离了实验里的共享盘 ready 文件，代表真正的传输
   时长；实验中的 `e2e_ms` 若包含外置 ready 文件等待，不代表 Mooncake 本身
   的延迟，因此这里用 `put_ms + get_ms` 做公平比较。

## 速度对比结论

- **纯 I/O 层面**：共享盘更快。文件写入/读取的带宽大约
  `1.5–1.8 GB/s`，略高于 Mooncake 的 `1.2–1.5 GB/s`。
- **实际端到端链路**：Mooncake 更快，且全程优于共享盘。
  - `4096`：Mooncake `420.9 ms` vs 共享盘 `6.214 s`
  - `131072`：Mooncake `10.560 s` vs 共享盘 `20.152 s`
- **长度相关边界**：在这次测到的 `4k–128k` 范围内，没有看到
  共享盘反超 Mooncake 的长度边界；越长时 Mooncake 的优势越明显。
- 一个更可能的边界出现在 **4k 以下**：

  - 如果训练侧已经提前知道文件路径，并且共享盘已热起来，
    文件方式可能因为 `load_file` 几乎为 0ms 而更快；
  - 如果需要等远端文件可见，Mooncake 仍是更快的那一侧。

## 为什么共享盘 IO 更快、端到端却更慢

可以把两种路径理解为：共享盘是“先把包裹放入公共仓库，对方再查库存并取件”；Mooncake 是“登记一个编号，对方拿编号直接走数据面取整块对象”。

共享盘的纯 `save_file + load_file` 只测了“读写文件的传送带速度”，没有完整覆盖跨节点真实链路：

1. **可见性等待**：写入函数返回不代表另一节点已经稳定看到完整文件；共享文件系统还要做元数据更新、缓存一致性和提交同步。
2. **文件系统开销**：另一侧读取前通常涉及路径解析、元数据查询、`open/read` 多次 RPC；这些小操作在等待链路中会被串行累加。
3. **读文件可能掩盖真实成本**：`safetensors.load_file` 可能使用 mmap，真正触发大块读取的时刻可能落在显式计时之外，也可能被 page cache 掩盖。
4. **测量口径不同**：共享盘“纯 IO”接近“已知路径 + 一端本地读写”；真实传输要求“另一节点读到完整数据”。

Mooncake 端到端更快，主要不是因为裸带宽更高，而是路径更简单：

1. 一个 key 对应一整块 bytes，没有目录、文件名、mtime、分页等文件语义。
2. `put` 成功后 key 可直接从对象元数据服务查到，不需要轮询文件是否出现。
3. `get` 对象已知，数据直接走 Mooncake 数据面，避免 NFS/分布式文件系统的多次 RPC 和可见性问题。

因此结论是：

> 共享盘胜在顺序读写带宽，慢在文件可见性、元数据同步和多层文件系统路径；
> Mooncake 裸带宽略低，但控制开销更小、传输路径更短，所以端到端时延更低。

## 扩展到单机 16 卡 / 双机 32 卡

当前轻量 benchmark 只测了**一个 producer、一个 consumer**，没有测训练侧
`dp_size=16` 或 `dp_size=32` 时的并发读。因此它只能回答单流可达性和单流时延，
不能直接把 `10.56s` 这类单对象结果线性外推到 16/32 张卡。

### 单机 16 卡的实际读取形态

`train-glm52-1node.sh` 使用 `torchrun --nproc-per-node 16`，
`speculators/train/distributed.py` 默认 `sp_size=1`，所以 `world_size=16` 时：

```text
dp_size = 16
each rank has its own DataLoader
each rank receives a distinct packed batch
```

`MultipackDistributedBatchSamplerV2` 是 rank-partition 的 LPT packing，
不是 16 张卡共享同一个 sample。因此每个 global rank 得到的记录和 hidden-state
key/file 通常不同。

原始 DataLoader 配置还有：

```text
num_workers   = 12
prefetch      = 6
max_transfer_workers = 4
```

在不采用 PR #3 的情况下，这会让每个 DataLoader worker 都可能创建各自
Mooncake/ADXL client；极端上限不止 16 个 client，而是可能接近
`16 ranks × 12 dataloader workers`。这正是当前问题被放大的原因。

采用 PR #3 后：

```text
one rank -> one in-process Mooncake/ADXL client
per-rank RPC serialized by lock
HTTP/sampling threads are concurrent, but store RPCs are orderly
```

所以单机 16 卡下：

```text
one rank-level get stream per card/rank;
16 concurrent streams in total;
each stream usually reads a distinct sample
```

### 16 卡场景下哪种传输更快

在不知道共享盘后端、拓扑和实际 prefetch 压力前，最稳妥结论是：

- **Mooncake 更可能保持更好**，因为它减少了 per-file metadata 请求,
  且与 HPU/RoCE/ADXL 数据面绑定；
- 但当 16 个 rank 的请求聚集时，Mooncake 也会进入**多用户网络/内存注册/CPU prepare** 状态，真实吞吐不再是单流吞吐。
- 共享盘只有在以下情况下才可能反超：
  1. 文件提前写完、ready 延迟已被隐藏；
  2. 存储后端带宽极高，且 metadata server 并发较好；
  3. Dataset/Dataloader prefetch 让远端可见性等待完全消失。
- 若 16 张卡读的是**不同 sample**，共享盘不能通过多进程缓存共享获利；NFS 客户端还可能成为瓶颈。
- 如果所有 rank 共享读同一个 file/key，结论才需要重新评估，因为共享盘可能读本地缓存、Mooncake 可能多次独立传输。

因此，16 卡更可能仍是 Mooncake 更好，但需要专门并发 benchmark 证明。

### 双机 32 卡

双机 32 卡是更真实的分布式训练形态：

```text
world_size = 32
each card/rank gets a distinct packed batch
Mooncake client per rank (with PR #3)
```

目标读侧会有 32 个 rank-level consumer streams，且分布在两台训练机上。
如果仍然只有一个 vLLM producer：

- Mooncake 的瓶颈可能从单流延迟变为 producer/client/Master 侧吞吐;
- 如果 master 资源不足或 segment/local-buffer 太小，吞吐会下降甚至变得不稳定;
- 每个 hidden-state sample 仍然是一次完整对象 get，不会因为训练侧从一台变成两台就自动变为本地读取；
- 共享盘则要同时承受来自两台训练机的 32 个 rank 读取流，NFS server 和两个训练节点的 NFS client 都可能成为瓶颈。

因此双机 32 卡下，Mooncake 的**可扩展性优势和不存在远端文件可见性问题的优势更明显**。
但拓扑流量也更真实：

```text
vLLM node
   -> 32 concurrent hidden-state get streams over two nodes
```

最终瓶颈通常是：

1. 推理侧 outbound NIC；
2. Mooncake master/metadata 的并发处理能力；
3. Mooncake segment/local-buffer 与相关内存注册压力；
4. training node CPU/memory prepare；
5. per-rank Mooncake client lock serialization。

共享盘对应的瓶颈通常是：

1. NFS/共享存储 server outbound 带宽；
2. metadata server；
3. 远端可见性 / ready 文件 polling；
4. 两个训练节点的 NFS client 并发吞吐；
5. vLLM 侧 `save_file` 并发写入。

在没有并发实测前，不能把单流结论和这些容量限制直接合并写成绝对结论。


## 主要建议

1. **训练侧不要等共享盘文件 ready，改成直接拿 Mooncake 的 handle 轮询**。
   这样可以避免文件系统可见性这一步。
2. 若要复现 PR #3 的可用路径，把 `mooncake_store.py`
   中的 `put_from/get_into` 改成 `put/get` 方案是可行的，
   不需要完整跑训练流程。
3. 对 128k 到 64k 这一段，Mooncake 已经比共享盘快，说明在当前环境下
   应优先保留 Mooncake 通道。
4. 下一步若要进一步提速，可实验更大 `global-segment-gib` 与
   `local-buffer-gib`，并观察是否能把 `131072` 的 `put+get`
   从 `10.560 s` 压到更低。
