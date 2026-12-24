# MVP-B 实现与运行

默认 API 模式仍为 hybrid。新增 associative 和 associative_hopfield，为实验模式；线索拆解默认 local，可显式选择 llm。数据迁移版本 0003，继续仅对原子事实生成向量，learned_weight 约束为零。

## 启动与使用

```powershell
.venv/Scripts/python -m alembic upgrade head
.venv/Scripts/python -m ame.cli backfill-mentions
./scripts/start.ps1 -Build
.venv/Scripts/python -m ame.cli recall "采购交接任务" --mode associative_hopfield --explain
```

Python 客户端支持 `client.recall(query, mode="associative", cue_mode="local", explain=True)`。HTTP 仍为 POST /v1/recall。三个独立配置开关为 AME_MULTI_CUE_ENABLED、AME_GRAPH_ENABLED、AME_HOPFIELD_ENABLED。关闭功能时响应明确标记 degraded_reason 和实际 retrieval_mode。Embedding 失败不自动改为词法召回。

## 数据与一致性

fact_entity_mention 通过复合外键绑定事实、实体和具体 evidence/source，触发器校验位置位于可访问证据内。所有新表 FORCE RLS。原文不复制到提及表。未消解提及与当前用户身份锚点不用于共享实体桥接。

抽取提示词 要求保留否定、模态、陈述人和原文提及。REPORTED 事件记录陈述来源时间，time_expression 保留被陈述事项的时间限定。模型格式错误只记录白名单字段路径与错误类型；最多一次修复；失败诊断在 GET /v1/jobs/{id} 的 result.diagnostics 中查看。未知字段名统一替换，模型原始非法响应不进入日志。

默认提示词为 `extract-v5.txt`、`answer-v5.txt`、`verify-v4.txt`，远程线索拆解使用 `cues-v1.txt`。客体互斥条件写入JSON Schema并提供安全规则码，拒绝“只有采购记录名词却无购买动作”的purchased候选；回答同时检查是否答题、主体/关系槽位及转述限定。模型验证仍可能出错。`AME_EXTRACTION_PROMPT`、`AME_ANSWER_PROMPT`、`AME_VERIFICATION_PROMPT`可固定版本；使用自定义版本时需提供相应的提示词文件。

回填只利用已有主体/客体实体/说话人字段，在证据内唯一定位原名；不猜测字面值类型和缺失地点。每批最多 200 条，保存 UUID 游标，重复运行幂等。旧事实缺少地点提及的覆盖缺口单独报告，需要获准重新抽取才能补齐。

新增提及写入与事实激活同事务。删除立即清除受影响提及，异步清理通过剩余提及保护共享实体。关联不是必要依赖；删除桥接来源不会删除独立事实。新模式在 REPEATABLE READ 中加载事实和图，结束后检查 epoch；变化时整图重算，向量跨重算复用；最多三次 epoch 重试，含补向量阶段最多六次快照尝试。

## 算法落地

1. Cue：完整查询权重 1，最多三个附加原文片段权重 0.5；可见实体最长匹配优先，再按可见语料 IDF 选词。LLM 可选拆解只允许原文连续片段，一次请求，非法则回退本地。
2. 每 cue ANN/BM25 各 50，RRF(k=60)按 cue 权重求平均；保留完整查询前100、各附加 cue 前20，再按融合分补齐，总候选最多300。沿用 HNSW 参数和精确补足。
3. Hopfield：float64；beta=10、原始查询残差 rho=.7、最多3轮、epsilon=1e-4、最大漂移1-cos=.2。稳定 Softmax，最终权重重新对应最终接受的查询状态。保留候选ID、轮数、熵和停止原因。零轮 Softmax 排序与点积一致，无独立寻址增益。
4. Seed：排名校准 1/log2(1+r)，同分最小名次。普通 .5D+.5B；Hopfield .3D+.3B+.4H；正余弦限制，阈值.1，前30归一化。没有种子则基础召回并标记。
5. 图：计算节点为事实；同事件权重1，共享有证据实体权重.55；同对取最大权重并保留见证关系。争议节点不向外传播，未消解事实不做跨事件桥梁。上限3投影跳、500事实、5000有向边、每事实20出边。SQL先过滤身份/项目/来源/会话/时间/删除/来源链，再选邻居。
6. 转移 P[j,i]=w[j,i]/max(1,所有合格出边权重和)。分母在截断前SQL聚合；截断后不重新归一化。弱边不被放大。
7. 传播 b'=0.5b+0.8P^T b；累计 L=sum(b[0..3])，排序能量 G=L-1.875*a0。NumPy bincount 实现稀疏累加。单位种子质量下累计质量上界6.187。非线性分支独立运行，Top7抑制.15，gamma5/theta.5、零点校正Sigmoid，默认不用于排序。
8. 最终 .8/(60+基础排名)+.2/(60+传播排名)，缺席贡献0；最终K默认20。路径按轮次动态规划，每节点每层前3条，展示事件/实体/提及ID，标注代表性、自身保留与环路。路径不是完整能量分解，也不是主张证据。
9. 回答与验证只接收事实、证据、有效时间、冲突状态；剥离联想路径和相关性分数。模型验证并非真实性保证。

**已确认的排序限制：**基础候选>=20时，仅图发现的节点无法进入Top20：它最多获得.2/61，而第20个基础节点至少有.8/80。因此目前图收益主要是基础候选内部重排；完整向外补齐能力受到这条已批准公式限制。保持实验模式，后续需单独决定候选筛选或图结果配额，不能把“图可达”当成“最终返回”。

## 评测与复现

```powershell
$env:AME_RUN_INTEGRATION='1'
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m ame.cli generate-v2
.venv/Scripts/python -m ame.cli benchmark-v2
.venv/Scripts/python -m scripts.cloud_mvp_b
```

最后一条只预览，不请求云端。真正云端运行需要确认新预算后使用 `--execute --max-calls 100`。`.env.cloud` 对应的独立 ame_cloud 数据库也需要迁移至0003。不会自动执行云端迁移或请求。

原synthetic-v2三跳题混淆任务地点和所需对象地点。默认生成器已升级synthetic-v2.1，明确询问“要求使用的对象”的验收地点；保留version="synthetic-v2"以重放历史输入。旧检索统计不作为新版效果结论。批准的云端夹具仍冻结原题作为错误关系转移回归。

synthetic-v2：固定种子，100故事、1000消息、300问题、4用户均有聊天和工作来源；故事按40/60分dev/test。每个事实独立标签。A-J覆盖向量、BM25、混合、事件补充、多cue、单次join、Hopfield、传播、组合、非线性。金标准/自动抽取独立报告。两跳/三跳为投影跳数；每一投影边对应两侧实体提及或事件归属，不宣称因果关系。

评测缓存仅用于隔离合成评测，以模型标识+文本摘要为键。正式线上无跨请求向量缓存。请求预算在SQLite中BEGIN IMMEDIATE原子预扣，中断也占额度、重启不能重新获得已用额度；不同limit不能覆盖现有run。缓存和预算文件忽略git。耗尽写报告后停止。

报告保存逐题必要/实际证据、候选/可达覆盖、精度、完整召回、截断、耗时；按故事2000次配对bootstrap。离线词法哈希与固定夹具只验证工程行为，不能证明云端语义效果。自动通道分解差异记为抽取错误，不强行匹配为成功。FMR与拒答正确性需独立回答标注，未测保持null。

需要运行验收和性能测试时，先查看 `python -m scripts.acceptance_benchmark --help` 与 `python -m scripts.acceptance_performance --help`。后者使用前者创建的评测数据。
