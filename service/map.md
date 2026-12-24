# AME 项目导航

日常开发从下表选一行。文件名默认相对 `ame/`，省略 `.py`。安装、请求示例、故障排查看 [README](README.md)。

| 要查什么 | 从哪里读起 |
|---|---|
| HTTP 接口、身份与请求结构 | `api.create_app` → `domain`、`config` |
| 消息写入和后台任务 | `ingestion.submit_message` → `worker.Worker.run_once` → `ingestion.activate` |
| 实体、提及、谓词限制 | `entities`、`mentions`、`predicates` |
| 默认检索 hybrid | `retrieval.retrieve` → `algorithms`（向量、BM25、RRF） |
| 实验性联想检索 | `associative.retrieve_associative` → `cues`、`graph`、`associative_math`，见 [算法说明](docs/mvp-b.md) |
| 模型、提示词与回答核验 | `providers`、`prompts/`、`answers`、`question_scope` |
| 纠正、撤回与清理 | `revision`、`deletion`、`worker` |
| 数据库与租户隔离 | `storage`、根目录 `migrations/`，见 [实现说明](docs/implementation.md) |
| CLI、客户端与评测 | `cli`、`client`；评测看 `evaluation`、`associative_evaluation`、`dataset_v22`、`ablation`、`budget` |

**根目录命令**（PowerShell，已激活虚拟环境）

- 启动服务用 `./scripts/start.ps1 -Build`，需要 Docker。演示用 `python -m ame.cli demo`。
- 快速测试用 `python -m pytest -q`。已迁移的测试库可运行 `./scripts/test.ps1`。回归样本在 `tests/fixtures/`。
- 找符号用 `rg -n "符号名" ame tests scripts`。运行配置参考 `.env.example`。

论文及实验实现见[研究导航](../map.md)。
