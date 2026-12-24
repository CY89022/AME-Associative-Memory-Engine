# AME — 有证据来源的个人与工作记忆服务

[项目导航](map.md) · [实现说明](docs/implementation.md) · [联想检索](docs/mvp-b.md)

AME 使用 FastAPI、后台 worker 和 PostgreSQL / pgvector 保存带原文证据的事实，支持异步写入、历史查询、纠正和删除。默认用向量与 BM25 混合检索，按 RRF 合并结果。多线索、Hopfield 和图传播可通过实验模式启用。

同一用户的个人聊天和工作 Agent 默认共享记忆。每个 API Key 绑定服务端的租户、用户和来源应用，客户端不能通过请求体选择用户。示例中 `demo-personal` 与 `demo-work` 共享用户，`demo-other` 为另一用户。

## 启动

需要 Docker Desktop（Linux containers）。PowerShell 7：

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
./scripts/start.ps1 -Build
```

启动脚本处理 Windows 中文目录触发的 Docker BuildKit session-header 错误。Linux/macOS 或 ASCII 路径也可直接 `docker compose up -d --build`。

打开 <http://127.0.0.1:8000/docs>，点击 Authorize，填写 `demo-personal`（若 UI 未显示认证按钮，请在接口的 `x-api-key` 参数填写）。健康检查：<http://127.0.0.1:8000/ready>。

默认端口：API 8000、数据库 55432，仅绑定 127.0.0.1。数据库端口占用时设置 `AME_DB_PORT`，并相应修改本机 `.env` 的数据库 URL；容器内部 URL 已单独配置。

示例密码和 API Key 仅用于本地开发。服务不提供公网部署或账号注册流程。

## 模式说明

`.env.example` 显式启用 `AME_PROVIDER=offline`：这是确定性测试夹具，向量由词法哈希产生，**不是语义模型**。抽取仅识别以下演示语法：

- `我在水果店买了香蕉。`
- `我喜欢苹果。`
- `我的回答风格是简洁。`
- `项目数据库是PostgreSQL。`
- `任务报告001的状态是进行中。`

不匹配的消息返回 `OFFLINE_FIXTURE_NO_MATCH`，不能据此评判实际抽取能力。默认配置以外未配置供应商时，服务明确报告不可用，不会自动降级为夹具。

真实模型：在 `.env` 设置 `AME_PROVIDER=cloud`、LLM/Embedding 各自的 `BASE_URL`、`API_KEY`、`MODEL`、Embedding 维度与版本。适配器使用 `/chat/completions` 和 `/embeddings`，base URL 应已包含供应商所需的 `/v1` 前缀。`AME_JSON_MODE`、`AME_SEND_TEMPERATURE` 可按供应商能力关闭。密钥不入库、不写日志。

**首次迁移前确定维度**。数据库固定维度、每用户绑定模型标识。更换维度或模型需建立新的开发数据库和重新导入；v1 不包含在线换模型迁移。不要直接对含有效记忆的数据库修改模型配置。

DashScope 原生 Embedding 服务设置 `AME_EMBED_PROTOCOL=dashscope`，Base URL 使用工作空间的 `/api/v1` 地址。适配器自动添加 `services/embeddings/text-embedding/text-embedding`，发送 `input.texts`，读取 `output.embeddings`；默认协议仍为 OpenAI 兼容格式。

## 本机开发与演示

```powershell
python -m venv .venv
./.venv/Scripts/python -m pip install -r requirements.lock
./.venv/Scripts/python -m pip install --no-deps -e .
./.venv/Scripts/python -m ame.cli demo
./.venv/Scripts/python -m ame.cli recall '我的回答风格是什么？'
```

`demo` 执行：写入详细偏好 → 等待 worker → 纠正为简洁 → 当前及历史查询 → 删除两个来源 → 检查空结果。`recall --answer` 在云端模式中执行回答生成和独立验证；离线模式只返回证据。

仅数据库放在 Docker 时，本机运行：

```powershell
docker compose up -d db
./.venv/Scripts/alembic upgrade head
./.venv/Scripts/python -m ame.worker
# 另一终端：
./.venv/Scripts/uvicorn ame.api:app --host 127.0.0.1 --port 8000
```

## API 与数据流

请求头：`X-API-Key: demo-personal`。所有消息时间若无时区，按 Asia/Shanghai 解释。

```json
{
  "external_message_id": "message-001",
  "conversation_id": "conversation-001",
  "role": "user",
  "text": "我在水果店买了香蕉。",
  "sent_at": "2026-11-10T09:00:00+08:00",
  "project_id": null
}
```

提交至 `POST /v1/messages`，返回 202 和来源／任务 ID。通过 `GET /v1/jobs/{id}` 等待 SUCCEEDED。角色为 assistant 的消息仅作为上下文；工具消息为 REPORTED。HTTP 202 不表示记忆已激活。

`POST /v1/recall` 接受 `query`、`limit`、`project_id`、`source_app`、`conversation_id`、`as_of`、`mode`。默认 `hybrid`；另有 `dense_only`、`lexical_only`、`hybrid_no_context`、`associative` 和 `associative_hopfield`。云端向量失败不会静默降级。

返回事实、原文摘录、来源、有效时间、冲突状态、各路分数、直接事件路径及分阶段耗时。`provenance_status=VALID` 只表示出处完整；不等于事实被外部证实，更不等于能够支持问题答案。

纠正接口：`POST /v1/memory/corrections`，字段见 OpenAPI。`STATE_CHANGE` 保留过去有效版本；`RETRACTION` 表示过去记录错误，历史查询也不再使用旧主张。纠正异步执行，初次版本检查和 worker 提交前版本检查都必须通过；后者失败通过任务状态报告。

删除接口：`DELETE /v1/memory/sources/{id}` 立即停用依赖，再由 worker 清理。响应包含 `purge_job_id`。删除纠正来源后，先标记争议，后台重放剩余修订再恢复合理版本。已经传给调用者的响应及云端供应商保留不属于本地删除范围。

## 测试和评测

```powershell
# 无需数据库
./.venv/Scripts/python -m pytest -q
./.venv/Scripts/ruff check ame tests migrations scripts

# 以下命令需要已迁移的离线测试库
./scripts/test.ps1
./.venv/Scripts/python -m ame.cli generate
./.venv/Scripts/python -m ame.cli benchmark --output results/offline-baseline.json
```

`pytest` 默认跳过数据库集成测试，必须设置 `AME_RUN_INTEGRATION=1` 或使用测试脚本才能执行真实数据库验证。测试为每个案例创建独立租户，不清空已有数据。

生成器固定种子产生 1000 条消息、200 个问题，以故事分组为 dev/test。运行 gold 和 automatic 两条写入路径，分别对照四种检索配置。离线评测只能说明工程与词法夹具的行为。云端命令必须显式设置 `--max-calls N`；可加 `--answers` 输出需要独立标注的生成回答。FMR 没有独立标注时保持 null，不能把模型自我验证当作真实正确率。

每次 benchmark 创建独立测试租户，写入合成数据。输出只含合成数据 ID、指标和失败样例。运行输出放在被 Git 忽略的 `results/`。测试使用 `tests/fixtures/` 下的固定样本。

实际云端小样本验证会产生费用。确认预算后，在已激活的虚拟环境中运行 `python -m scripts.cloud_smoke`：从 `.env.cloud` 加载配置，在独立 `ame_cloud` 数据库验证购买、计划、否定、修订、项目过滤、隔离和删除。该脚本使用共享请求计数器限制云端调用，并输出 `results/cloud-smoke-50.json`；生成回答必须另外审阅，不能把验证模型自己的判定当作独立的 FMR 标签。

## 运行与故障定位

- `docker compose logs --tail 100 api worker`：只记录任务 ID、阶段、错误码，不打印原始消息。
- 任务 FAILED：检查 `error_code`，修复配置后调用 `/v1/jobs/{id}/retry`。重复重试不会重复激活事实。
- `embedding_model_mismatch`：当前配置与已有向量不一致；恢复配置或为新模型新建数据库。
- `correction_slot_mismatch`：纠正后的主体／谓词／项目／模态／说话人不同；不能用错误目标替换其他事实。
- `version_conflict`：读取当前版本，重新明确纠正目标。
- `provenance` 拒绝：摘录不存在、歧义、来源已删，或缺少当前消息支持。
- 被跳过消息默认 30 天清理；若仍是活跃事实的必要上下文，则保留到其依赖解除。
- `docker compose stop` 停止服务；不要删除数据库卷，除非明确要清空开发数据。

## 已知边界

历史 synthetic-v2.2 评测覆盖两个通道、17 种配置和 300 个问题。10,200 条检索结果与缓存回放一致，回答修复后的 12 个回归样例状态符合预期。该评测没有显示 Hopfield 迭代的独立收益，独立人审准确率和错误记忆率仍未测量。详细算法与排序限制见 [联想检索说明](docs/mvp-b.md)。
