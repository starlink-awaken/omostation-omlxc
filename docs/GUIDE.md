# OMLXC 引导与使用手册

> 本地算力运行时：守护进程、物理放置与算力驾驶舱。

## 这是什么

OMLXC 把本机/私有的算力（GPU/统一内存）封装成可调度资源：
`omlxcd` 守护进程负责探活与放置，`omlxc` CLI 提供状态、解析、导览、诊断与作业管理。

## 安装

```bash
uv sync
```

## 快速开始

```bash
# 状态（读缓存，不探硬件）
uv run omlxc status

# 诊断守护进程
uv run omlxc doctor

# 节点与模型
uv run omlxc nodes
uv run omlxc models
```

## 命令参考

| 命令 | 用途 |
|---|---|
| `omlxc status` | 守护健康（缓存） |
| `omlxc doctor` | 健康检查（`--direct` 直接探硬件） |
| `omlxc resolve` | 把别名解析成完整模型规格 |
| `omlxc guide` | 按目标选出有界的只读工作流 |
| `omlxc nodes` | 查看算力节点 |
| `omlxc models` | 查看/控制模型放置 |
| `omlxc routes` | 解释本地物理放置决策 |
| `omlxc jobs` | 查看/控制持久作业 |
| `omlxcd` | 守护进程 |

## 示例

- [`../examples/omlxc_demo.sh`](../examples/omlxc_demo.sh)

## 延伸阅读

- [README.md](../README.md) · [../ARCHITECTURE.md](../ARCHITECTURE.md)
