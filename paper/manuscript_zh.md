# 面向可撤回长期记忆的不可变出处核、窗口阿贝尔统计与局部反事实重发现

**Chen Yu** · **ripeng qiu** · [y19960108@gmail.com](mailto:y19960108@gmail.com) · 2026 年 12 月

[英文原稿](main.tex) · [英文预印本 PDF](../output/pdf/AME-Chen-Yu.pdf)

---

## 摘要（Abstract）

从智能体的长期记忆中撤回一条来源，可能改变某个歧义短语最应指向的记录。如果只删除从该来源派生的边，记忆图可能缺失本应生效的替补关系。本文在不可变来源记录上分别维护显式修订与滑动窗口整数统计，并给出利用反向索引定位待修复位置的充分条件。在这些条件下，为各位置选择优先级最高的存活候选，就能得到与从头重建一致的绑定。

在 120 条受控事件流上，单次删源和连续三次删源后的索引修复均与从头重建一致，单次删源重读位置占比的中位数为 2.34%。在 Unified V4 的闭环合成检索实验中，图扩散与局部链装配在四节点预算内找回了 288 道题中的 240 条完整证据链。撤回后检索成功 25/72，其中目标工单进入前三个种子的 25 题全部成功。同一批检索记录下，标准提示与严格提示分别精确答对 212/288 和 211/288。在 LoCoMo 自然对话的 24 道多跳题上，四种方法均只命中 4 题。准确修复内部状态后，系统仍需解决自然对话中的证据检索问题。

---

## 1. 引言（Introduction）

持久记忆使大语言模型智能体能够跨会话串联零散观察、追踪演化的用户习惯、服从显式覆盖指令并撤回错误或被撤销的来源（Packer et al., 2023; Maharana et al., 2024; Wu et al., 2025）。构建在持续更新与撤回下保持一致的长期记忆引擎面临三个本质矛盾：

1. **跨跳可达性与查询正反馈漂移的矛盾**：当查询仅提及距离核心操作事实两跳以上的上游工单或别名时，静态混合检索（Lewis et al., 2020; Cormack et al., 2009）与一跳邻接查表无法触达目标关系。反之，将在线查询共检索直接反馈写入边权的无门控赫布记忆（Zhu et al., 2026）会在检索噪声或纯查询注入（Dong et al., 2025）下放大缺乏写入证据支撑的伪关联。
2. **含噪变点识别准确率与代数可逆抵消的矛盾**：软关系统计需要聚合含噪重复观察并遗忘陈旧习惯。带上下界截断的离散计数器在习惯迁移时抗尾噪能力强，但内层截断破坏单射与交换律，删源时需重扫历史；未裁剪浮点指数衰减和虽支持单步减法，却受困于早期长段旧习惯的指数长尾反扑与 IEEE-754 浮点非结合律误差（ $n=1000$ 时逐位一致率 `0/101`）；而依赖预设流终点的静态整数量化无法用于终点未知的无限在线流（单位贡献的固定起点量化在第 20,296 天首次超出双精度范围）。
3. **竞争性抽取下删源的非单调替补效应**：本文的仅过滤基线假设“撤回来源 = 墓碑化对应节点并过滤含该来源 ID 的派生边”。一旦写入期包含窗口同名实体竞争消歧（如将设备标签绑定至窗口内最高置信度声明），删除原胜出声明是**非单调**的——此前落选的次优存活声明会成为反事实赢家。仅过滤旧账本会直接切断替补证据链。

![图 1：闭环可撤回长期记忆架构总览](figures/fig1_architecture.png)

*图 1　记忆操作流程。实体链接在写入时缓存候选和反向依赖，显式修订在读取时遮罩窗口统计。撤回来源后，局部修复为受影响的提及重新选择候选。*

本文的主要贡献如下：
1. **精确上截断漂移分析与行归一化边界刻画（第 3.2–3.3 节）**：推导含上界截断 $`\min\{\eta, 1-aw\}`$ 的精确条件漂移，求得图 2(a) 的内部上根为 `0.9860`（ $D(1)<0$），通过构造中位逃逸仅 `17` 步的显式反例严格区分均值映射不动点与随机过程有限驻留（**命题 1**），并给出纯可塑行与混合结构—可塑行在行归一化下的精确偏导边界（**命题 2**）。
2. **无限视界窗口定点阿贝尔状态器与先验局部重发现定理（第 3.4 节、第 4 节）**：提出 `WindowedAbelianState` 整数群统计器，同时消除指数长尾干扰、浮点舍入漂移与无限视界量化溢出；在墓碑不压缩单调性与无关备选独立性（IIA）下证明**无需先跑全流重建即可先验锁定修复范围 $\widehat{L}(D)$** 的局部修复充分定理（**定理 1**），并给出压缩窗口、同轮互斥负依赖与传递共指链三类适用边界反例。
3. **状态修复与检索评测（第 5 节）**。分别评估受控图检索、冲突流状态恢复以及竞争消歧修复，并在 LoCoMo 对话和生成问答中检查方法的适用范围。

---

## 2. 相关工作（Related Work）

- **图增强与多跳检索**。词法与稠密检索提供互补的排序信号（Robertson & Zaragoza, 2009；Lewis et al., 2020；Cormack et al., 2009）。GraphRAG 根据实体图划分社区，生成社区摘要并汇总回答全局问题（Edge et al., 2024）。HippoRAG 使用个性化 PageRank 检索相关概念（Gutiérrez et al., 2024；Page et al., 1999）。
- **动态智能体记忆**。Synapse 使用扩散激活、侧抑制和时间衰减（Collins & Loftus, 1975；Jiang et al., 2026）。HeLa-Mem 根据检索中的共同激活强化连接（Hebb, 1949；Zhu et al., 2026）。其他系统探索了上下文管理、笔记链接、记忆整合与时间关系（Packer et al., 2023；Xu et al., 2025；Chhikara et al., 2025；Rasmussen et al., 2025）。只读查询可切断从检索噪声到边权更新的直接反馈路径。
- **机器遗忘与增量维护**。借鉴机器遗忘中的重建对照（Bourtoule et al., 2021），本文仅比较存活来源派生的记忆状态。数据库溯源解释源记录如何形成派生结果（Green et al., 2007），增量视图维护研究如何随源数据变化更新结果（Gupta et al., 1993）。在滑动窗口统计的背景下（Datar et al., 2002），本文区分已知贡献抵消与最大值候选被删除后的重新选择。

---

## 3. 理论分析（Theoretical Analysis）

### 3.1 流式记忆与墓碑模型
智能体按序接收流 $X = (x_1, \dots, x_T)$，包含用户事实消息、显式硬覆盖指令、时刻 $\tau_q$ 的只读查询，以及将删源集合 $D$ 加入墓碑集 $\mathcal{T}_t$ 的撤回请求。删后存活流 $X^{-D}$ 以墓碑占位，不压缩原始流坐标。

### 3.2 上截断共检索漂移与有限随机驻留
在 HeLa-Mem 式（1）的共激活规则上显式增加上下界截断（Zhu et al., 2026）。对无写入事实支撑的边权 $w_t \in [0,1]$，考虑含上截断的共检索更新 $w_{t+1} = \mathrm{clip}(aw_t + \eta I_t, 0, 1)$（ $a = 1-\lambda, \lambda \in (0,1), \eta > 0$），其中条件共检索概率为 $p(w_t) \in [0,1]$。 下述逃逸界另假设给定全部既往历史时的共检索概率也为 $p(w_t)$。

> **命题 1（上截断条件漂移、均值稳定性与有限驻留）**
> 单步条件期望漂移与均值映射分别为：
>
> ~~~math
> D(w) = \mathbb{E}[w_{t+1} - w_t \mid w_t = w] = -\lambda w + p(w)\min\{\eta,\, 1 - aw\}, \qquad F(w) = w + D(w).
> ~~~
>
> 特别地， $`D(1) = -\lambda + p(1)\min\{\eta, \lambda\} \le 0`$，故 $w=1$ 为吸收点**当且仅当** $\eta \ge \lambda$ 且 $p(1)=1$。
> 1. **三均值不动点**：若 $p$ 连续且存在 $0 < u < v < 1$ 使 $D(0)>0, D(u)<0, D(v)>0, D(1)<0$，则 $(0,u), (u,v), (v,1)$ 各至少存在一个均值不动点。若各区间根唯一、避开折点 $(1-\eta)/a$ 且横截，并且 $p$ 非减且在各根处可微，则外侧二根满足 $0 \le F'(r) < 1$（局部渐近稳定），中间根满足 $F'(r_{\mathrm{mid}}) > 1$（排斥不稳定）。
> 2. **随机轨迹的有限逃逸**：对高权区 $H = [h, 1]$（ $h>0$）及退出时刻 $`T_{\mathrm{exit}} = \inf\{t \ge 1 : w_t < h\}`$，只要 $\sup_{w \in H} p(w) \le 1 - \delta$（ $\delta > 0$），取整数 $m$ 使 $a^m < h$，即有 $\Pr(T_{\mathrm{exit}} > n) \le (1-\delta^m)^{\lfloor n/m\rfloor}$ 且 $\mathbb{E}[T_{\mathrm{exit}}] \le m/\delta^m < \infty$。因此，均值映射存在双稳态根本身**不能推出**随机过程的永久锁定或长驻留。

![图 2：命题 1 与命题 2 的理论曲线与动力学验证](figures/fig2_theory_dynamics.png)

**图 2**：命题 1 与命题 2 验证。(a) 精确上截断漂移 $D(w)$（ $\lambda=0.005, \eta=0.02$）：上截断使 $w \to 1$ 时漂移向下弯折，三根位于 `0.0400`、`0.3010` 与内部根 `0.9860`（ $D(1) = -3.70\times 10^{-3} < 0$），图中写入门控曲线的零点四舍五入为 `0.0150`，超过该零点时漂移为负。(b) 24 节点 600 步耦合扩散：25 步噪声突发后，无门控 $w_{AX}$ 在第 150、300、450 和 600 步四个观测点的取值范围为 0.985–1.000（图示代表种子 20261201），汇总五个种子的同一组观测点后为 0.970–1.000，写入门控保持 $w_{AX}\equiv 0$。(c) 纯可塑行上 `ROW` 在 $\Delta t \in [0,120]$ 内得分恒为 `0.2275`，而次随机 `FLOOR`（ $b=1$）与 `LEAK` 严格单调衰减。

图 2(a) 中，令 $G$ 为标准正态分布函数， $z(w)=(0.2275w-0.08)/0.018$。无门控响应为 $p(w)=0.01+0.25[G(z(w))-G(z(0))]$，门控漂移为 $(c-1)w+0.0005(1-cw)$，其中 $c=\exp(-1/30)$。

**忽略上截断的反例。** 令 $\lambda=0.005$、 $\eta=0.02$、 $p(w)=0.01+0.5w$。若把有效增量直接写成 $\eta$，则未截断漂移为 $-\lambda w+\eta p(w)=0.0002+0.005w>0$，在整个 $[0,1]$ 上均为正，因而没有低根或中根，在 $w=1$ 处也会错误地给出正漂移。

**快速逃逸反例**：取 $\lambda=0.35, \eta=0.72$ 与严格递增光滑函数 $p(w) = 0.05 + 0.50/(1+e^{-(w-0.30)/0.03})$，完全满足命题 1(1) 的全部三根局部稳定条件（横截根 `0.1044, 0.2451, 0.7774`， $F'$ 分别为 `0.668 < 1`、`2.080 > 1`、`0.293 < 1`），但从高稳定根 $r_3$ 出发跌穿不稳定中根 $r_2$ 的**中位逃逸步数仅为 `17` 步**（2,000 次模拟，随机种子 2026121702，均值 22.8 步）。

### 3.3 纯可塑行与混合结构—可塑行的归一化抵消边界

> **命题 2（行归一化衰减抵消的充要边界）**
> 设非零非负行向量归一化为 $`R(w) = w / \|w\|_1`$，则 $R(u)=R(v) \iff u = cv\ (c>0)$。对含固定结构分量 $s \ge 0$ 与可塑分量 $b \ge 0$（ $S=\sum_k s_k > 0, B=\sum_k b_k > 0$，未逐项饱和）的混合行 $w(\gamma) = s + \gamma b$：
>
> ~~~math
> \frac{\partial R_j(w(\gamma))}{\partial \gamma} = \frac{b_j S - s_j B}{(S + \gamma B)^2},
> ~~~
>
> 混合行对衰减因子 $\gamma$ 不变当且仅当 $s/S=b/B$。纯可塑行 $w(\gamma)=\gamma b$（ $\gamma>0$）的归一化结果也不随 $\gamma$ 变化。对单行权重向量 $w$，次随机核的第 $j$ 个分量为 $`K_j^{\mathrm{FLOOR}}(w)=w_j/\max(1,\|w\|_1)`$。当 $`\|w\|_1\ge 1`$ 时，该分量等于 $R_j(w)$。行和小于 1 时，该分量等于 $s_j+\gamma b_j$，纯可塑行的转移质量随 $\gamma$ 线性衰减（图 2c）。

### 3.4 无限视界窗口定点阿贝尔抵消与先验局部重发现定理

连续浮点指数和 $H_T = \sum_\ell z_\ell e^{-(T-t_\ell)/\tau}$ 在双精度下不满足结合律（例如 $t=0$ 与 $t=1200, \tau=30$ 的两次单位正事件，撤回近期项后早期项被浮点完全吞噬归零 `0.0 != 4.25e-18`）；而静态终点整数量化 $\mathrm{round}(2^{48} z_\ell e^{-(T_{\mathrm{end}}-t_\ell)/\tau})$ 要求预知流终点 $T_{\mathrm{end}}$——若改按固定起点 $t=0$ 计算 $2^{48} e^{t/30}$，首次超出双精度范围的整数日为 $t=20,296$ 天。逐步量化还会引入与步长划分有关的误差。设 $\tau=30$，定义 $f_d(S)=\mathrm{round}(S e^{-d/30})$。取 $\Delta t=(1,1)$，两次单步量化与一次跨两步量化之差 $f_1(f_1(S))-f_2(S)$ 在 $S=2^{48}$、 $10$、 $2^{40}$ 时依次为 $-1$、 $+1$、 $0$。为此，我们在不可变时间戳上存储定点整数增量并在滑动窗口 $[T-\tau, T]$ 上求和，同时给出竞争消歧局部修复的先验充分定理：

> **定理 1（抵消与局部修复）**
> 1. **逐位精确的 $O(1)$ 窗口抵消**：假设入流与查询时刻合并在同一时间轴上时非递减，撤回在当前时刻处理。令每条已索引原子贡献 $\ell = (s_\ell, e_\ell, t_\ell, q_\ell)$ 携带定点整数权重 $q_\ell \in \mathbb{Z}$，时刻 $T$ 存活事件集 $E^\circ$ 上的活跃窗口统计量为 $S_e(T; E^\circ) = \sum_{\ell \in E^\circ : e_\ell = e, 0 \le T - t_\ell \le \tau} q_\ell \in \mathbb{Z}$。假设 $|q_\ell|\le Q$。单调推进窗口时，每个事件至多过期一次，单事件摊销操作数为 $O(1)$。游标到达当前时刻后，撤回一项已索引的活跃贡献仅需一次减法。Python 任意精度整数使结果与存活项重算逐位一致，位宽随活跃贡献总量变化。上述计数不含受影响绑定的修复。
> 2. **单调无交互候选集（IIA）下的先验局部修复**：设每个流位置 $i$ 的确定性发现算子为 $\Phi_i(X) = \psi_i(\mathcal{C}_i(X))$，满足：(i) **墓碑不压缩候选单调性** $\mathcal{C}_i(X^{-D}) = \mathcal{C}_i(X) \setminus D$（窗口端点不跨墓碑压缩，且位置 $i$ 的候选资格不依赖其他位置的绑定结果）；(ii) **无关备选独立性（IIA）**： $\psi_i$ 在候选集非空时按固定严格全序 $\succ_i$ 选取最高优先级声明，空集时不选赢家，故 $\psi_i(\mathcal{C}_i) \notin D \implies \psi_i(\mathcal{C}_i \setminus D) = \psi_i(\mathcal{C}_i)$。则**无需运行全流重建 $\Phi(X^{-D})$**，仅由写入期赢家反向表先验可观测集合
>
> ~~~math
> \widehat{L}(D) \triangleq \big\{ i : \psi_i(\mathcal{C}_i(X)) \in D \big\} = \bigcup_{d \in D} \big\{ i \in \mathrm{rev}[d] : \mathrm{winner}(i) = d \big\}
> ~~~
>
> 即严格满足 $`\{i : \Phi_i(X)\setminus D \neq \Phi_i(X^{-D})\} \subseteq \widehat{L}(D)`$。仅对 $`i \in \widehat{L}(D)`$ 在预缓存的有序正向候选表 $`\mathcal{C}_i(X) \setminus D`$ 上取首个存活候选，即可恢复与重建一致的事件和统计。除反向索引查找和筛选外，至多检查 $`\sum_{i\in\widehat L(D)}|\mathcal C_i(X)|`$ 个候选条目，包括被跳过的墓碑。

证明与适用范围反例见[附录 A](#appendix-a)。

---

## 4. 方法：四组件闭环架构（Methodology）

以下四项操作使用同一套来源和状态约定。第 5 节说明各实验实际调用的组件。

1. **不可变出处核与硬修订优先栈（`Revisions`）**：客观事实保留原始来源 ID 与时间戳；同一 $(\text{站点}, \text{协议})$ 的多次报告共用关系 ID，并将起止时间戳 $[t_{\min}, t_{\max}]$ 聚合至单一关系节点（杜绝克隆重复节点分流转移概率与霸占输出槽）；历史疑问句不入事实池。显式覆盖指令推入 `Revisions` 栈，撤回指令弹出栈项，全程不破坏底层软统计。
2. **滑动窗口定点整数阿贝尔统计（`WindowedAbelianState`）**：默认窗口 $\tau = 30$ 天、量化尺度 $Q = 2^{40}$、归一化尺度 $Z = 5$。令 $x=S_e(T)/(ZQ)$。受控图中的边均为双向边。观测与协议记录之间的权重为 $0.55+0.45\min(1,\max(0,x))$，协议与限制要求之间为 $0.55$。工单与登记、登记与观测、巡检声明与观测之间均为 $0.75$。修复后工单与巡检声明的绑定边权为 $0.75\min(1,q/Q)$，其中 $q$ 是该绑定的活跃整数和。同站点多协议按未截断整数和选路，评测查询不更新边。
3. **锐化种子、次随机扩散与严格局部激活链装配（`assemble_local`）**：对全库候选计算 1024 维点积与 BM25，倒数排名融合（RRF， $k=60$）融合前 50 名后按全候选通道 min-max 与逆温度 $\beta=10$ 锐化前 3 种子。两个通道分别在全库归一化，常数通道映射到零，两者取平均后在三个种子上计算 softmax。对比一跳查表 $a^{\mathrm{N}} = (1-\alpha)s + \alpha K^\top s$ 与迭代扩散 $a^{\mathrm{G}} = (1-\alpha)s + \alpha K^\top a^{\mathrm{G}}$（ $`\alpha=0.65, \|\Delta a\|_1 < 10^{-12}`$）。**局部链装配（ $K=4$）。** 以排名最高的记录为入口，定位站点时仅沿得分大于 $10^{-12}$ 的节点搜索。若入口本身是观测或协议记录，可直接确定站点，前缀取该站点的观测。否则在一至两跳路径中，以终点得分乘以沿途各边权重，选取分值最高且能确定站点的路径。一跳到达时前缀仅含入口，两跳到达时才保留入口和中间桥接记录。随后追加选定的协议与限制要求，按首次出现顺序去重，再按排名补满 4 槽。若无法定位站点，则直接返回排名前 4 的记录。最初版本取最早存活报告，临时覆盖撤回后的当前版本取窗口整数和最大的协议。
4. **正向候选索引局部重发现（`IndexedDisambiguator`）**：窗口（ $W=32$）消歧写入时同步保存按置信度与近距排好序的正向同名候选表 $\mathcal{C}_i$ 与反向表 $\mathrm{rev}[d]$（两者总条目数完全相等，512 步流中位数仅 `915` 条）。撤回声明 $d$ 时，从 $\mathrm{rev}[d]$ 筛出当前赢家为 $d$ 的位置并从 $\mathcal{C}_i$ 取首个未墓碑化声明，无需重扫窗口内空白或异名位置。替补贡献沿用原提及的时间戳，已过期的贡献不会重新激活。

---

## 5. 实验

本次复核在已有任务上锁定协议、源码和输入，主运行与重放分别写入新目录。除问答采集外，离线审计钩子阻断网络、子进程和凭据文件访问。计时单独存储。图 2 的动力学轨迹只用于解释命题 1 和 2。

### 5.1 受控检索与自然对话

开发集 8 簇，测试集 24 簇，各簇词表独立。每簇含 3 个主故事和 6 个干扰站点。复用 `qwen3.7-text-embedding-flash` 的 2,688 条 1,024 维冻结向量。每个故事各问一题一跳当前、二跳当前、一跳最初、二跳撤回后当前。测试共 288 题，每题最多返回 4 条记录。固定 $\alpha=0.65$，在开发集从 0.40、0.65、0.85 选参后 GC 总命中数相同。

每簇随机指定两个故事迁移，合计 48/72。早期 5 条报告中首条正确，其余各有 0.20 的误报概率。近期每组 9 条初始独立采样，误报概率 0.32，误报时等概率选择另外两个协议之一。正确数不足 5 则整组重抽，不强制末条出错。近期实测误报 174/648（26.85%），末条误报 21/72（29.17%）。多数约束有利于聚合，不能据此推断无约束流的表现。临时硬覆盖写入后撤回，查询日在第 64 天。

同一标签的巡检声明和错误登记分别以 7 和 9 的置信度参与竞争。工单先绑定错误登记，撤回该声明后分别执行索引修复与仅过滤。72 个测试故事的修复边均与排除错误登记后逐窗重建相同。直接题须覆盖观测、协议和限制，桥接题须覆盖工单、连接记录、协议和限制。时间意图由探针提供。非目标比例按返回槽位计算。

**表 1　完整链命中数。** 各探针分母为 72，前两列均不含撤回题。

| 方法 | 一跳当前 | 二跳当前 | 一跳最初 | 二跳撤回 | 总体 | 非目标比例 |
|---|---:|---:|---:|---:|---:|---:|
| NF | 0 | 0 | 0 | 0 | 0/288 | 61.81% |
| NC | 72 | 0 | 72 | 0 | 144/288 | 45.66% |
| GF | 0 | 0 | 0 | 0 | 0/288 | 59.81% |
| GC-Latest1 | 51 | 51 | 71 | 18 | 191/288 | 30.90% |
| GC-NoTime | 72 | 72 | 24 | 25 | 193/288 | 30.47% |
| GC-Filter | 72 | 72 | 71 | 0 | 215/288 | 28.99% |
| GC | 72 | 72 | 71 | 25 | 240/288 | 22.48% |

![图 3　分探针与总体完整链命中率](figures/fig3_retrieval_pareto.png)

以簇为单位做 10,000 次配对 bootstrap，报告百分位 95% 区间与双侧精确符号翻转检验。九项检索比较同族 Holm 校正。协议对 GC 规定六个最低增益，单位为百分点。相对 NC 的总体和二跳当前增益各至少为 15，相对 GF 的总体增益至少为 15，相对 NoTime 的最初版本增益至少为 20，相对 Latest1 的全部 216 道当前态增益至少为 10，相对 Filter 的撤回后增益至少为 30。六项均达标，且各自的 95% 区间下界均大于零，校正 $p<0.01$。

- **跨跳。** 一跳当前两法均为 72/72。二跳当前中 NC 只激活中间登记，无法到达站点，GC 为 72/72，NC 为 0/72，校正 $p=1.07\times10^{-6}$。GC 相对 NC 的总体增益为 33.33 个百分点，区间为 [30.56, 36.11]。相对 GF 的总体增益为 83.33 个百分点，区间为 [80.56, 86.11]。
- **版本。** 一跳最初 GC 为 71/72，NoTime 为 24/72，相差 65.28 个百分点，区间为 [62.50, 66.67]。唯一失误中，观测的 BM25、稠密、融合排名分别为 1、16、4。前三条均为限制要求。最高分要求记录经一跳到达协议记录，前缀只保留入口。装配器虽选到了正确的原始限制，但按排名补齐后仍缺少观测。
- **当前态。** 含撤回的 216 题中，GC 与 Latest1 分别命中 169 和 120，差 22.69 个百分点，区间为 [15.28, 30.09]。仅看前两列 144 题，两者分别命中 144 和 102，差 29.17 个百分点，区间为 [19.44, 38.89]。两项校正 $p$ 均为 $9.16\times10^{-5}$。
- **撤回。** GC 由仅过滤的 0/72 提升至 25/72，相差 34.72 个百分点，区间为 [23.61, 45.83]，校正 $p=6.10\times10^{-5}$。目标工单进入前三的 25 题全部成功。47 道失败题中目标的 BM25 排名均为第 1，稠密排名为第 6–12，RRF 第 4–8 名各有 12、15、14、5、1 题。前三位合计 141 条均为其他事故工单，登记记录为 0 条。修复后的边已存在，但目标工单没有获得种子权重。

**外部 LoCoMo 诊断。** 6 段对话共 60 题，单跳 24、多跳 24、时间 12。客观语句通过字面实体匹配两个较早轮次，若二者均早于桥接会话且无结构边，则向同一 30 天窗口写入关联。没有谓词标签时，链装配只返回连通路径。 $K=4$ 时 NF、NC、GF、GC 分别命中 26、28、31、31 题，多跳均仅 4/24。七项比较的最小可达 Holm $p=0.21875$，不足以支持显著性结论。

$K=20$ 采用扩散平排，循环注入 4 条开发轮次共 80 次。依次删除 3 个参与更新的来源，优先删除桥接来源。每次删除后从头重建，对会从噪声学习的无门控组重放噪声，按原始金标计分。无门控组在同一窗口内对每个共检索对加一。自然捕获非空的对话为 3/6，加噪前窗内仍有边的为 2/6。寄生率为非结构关联边中缺少自然捕获支持的比例。

| 方法 | 加噪前 | 加噪后 | 第三次删除后 | 加噪后寄生边 | 最大边误差 | 有序 Top-20 失配 |
|---|---:|---:|---:|---:|---:|---:|
| StaticGraph | 36/60 | 36/60 | 36/60 | 无关联边，未定义 | 0 | 0/180 |
| WindowedAbelian 写入门控 | 36/60 | 36/60 | 36/60 | 0/154 | 0 | 0/180 |
| UngatedHebb | 36/60 | 36/60 | 36/60 | 3,768/3,768 | 1.0 | 35/180 |

conv-42 的 7 个捕获事件在加噪前就已过期。首次删除桥接来源后，conv-44 的 24 条和 conv-50 的 130 条活跃门控边全部失去支持。从加噪结束到首次删除只推进了 0.0001 天，这段时间内没有边过期。命中数相同仍可能发生排序变化，不能据此推断自然对话上的普遍优势。

### 5.2 状态恢复、数值精度和局部重发现

**表 2A　240 条冲突流的状态恢复。**

| 方法 | 覆盖前 | 撤回后 | 遵从覆盖 | 还原软状态 |
|---|---:|---:|---:|---:|
| DiscreteWindow | 171/240 | 207/240 | 960/960 | 240/240 |
| HebbianDualTrack | 164/240 | 186/240 | 960/960 | 240/240 |
| LayeredAbelian | 149/240 | 187/240 | 960/960 | 240/240 |
| WindowedAbelian | 171/240 | 201/240 | 960/960 | 240/240 |

四法在 80 条开发流上均选择 30 天。DiscreteWindow 与 WindowedAbelian 在开发集上同为 62/80。测试集上，WindowedAbelian 比 LayeredAbelian 多恢复 14 条，弥合了后者与 DiscreteWindow 之间 20 条差距的 70%。

四项配对双侧精确符号翻转检验组成一个 Holm 校正族。按原始 $p$ 值从小到大排列，乘数依次为 4、3、2、1。以下增益和 95% 配对 bootstrap 区间均以百分点为单位。

- LayeredAbelian 减 DiscreteWindow 为 $-8.33$，区间 $[-12.50,-4.58]$，校正 $p=3.52\times10^{-4}$。
- WindowedAbelian 减 LayeredAbelian 为 $+5.83$，区间 $[2.08,10.00]$，校正 $p=0.0198$。
- WindowedAbelian 减 HebbianDualTrack 为 $+6.25$，区间 $[1.67,10.83]$，校正 $p=0.0213$。
- WindowedAbelian 减 DiscreteWindow 为 $-2.50$，区间 $[-4.58,-0.83]$，校正 $p=0.03125$。

**表 2B** $n=1000$ 时单次删除与一次读出，101 次配对试验。

| 方法 | 检查数 | 逐位一致 | 误差在 $10^{-12}$ 内 | 最大误差 | P50 / P95（微秒） |
|---|---:|---:|---:|---:|---:|
| DiscreteWindow | 999 | 101/101 | 101/101 | 0 | 144.50 / 157.50 |
| HebbianDualTrack | 1000 | 101/101 | 101/101 | 0 | 985.80 / 1161.30 |
| LayeredAbelian | 1 | 0/101 | 101/101 | $6.61\times 10^{-13}$ | 3.60 / 4.90 |
| WindowedAbelian | 1 | 101/101 | 101/101 | 0 | 5.70 / 7.70 |

每个长度 100、300、1000 各预热一次后交替顺序测试 101 次，计撤回和一次读出。窗口整数逐位一致 303/303，中位耗时为 2.8、4.1、5.7 微秒。浮点指数内和与高精度求和参考逐位一致 8/303，在 $10^{-12}$ 容差内为 303/303，在 $n=1000$ 时，表 2B 的最大内和误差为 $6.61\times10^{-13}$，最大读出误差为 $4.03\times10^{-14}$。离散截断法重算活跃窗需 $O(|W_e|)$，当前实现还要遍历保留历史以筛选活跃项。本基准所有项均活跃，删除后重扫 999 项。窗口整数此时只查找一次，无过期推进。在 25,000 天压力测试中，删除近期项和过期项各查找一次，分别推进 1 和 0 个过期槽，结果与重建逐位一致。

**表 2C　首删及连续三删。** 120 条长度为 512 的流，回看 32 个原始位置，统计窗跨度为 128 个位置。提及置信度除以 10 后量化，按活跃非零整数和排序。每步由独立重建选出绑定数最多、并列时最早的声明，三法共用删除序列。

| 修复方法 | 绑定 | 边和 | Top-4 | 三项联合 | 最大误差 | 连续三步均联合一致 |
|---|---:|---:|---:|---:|---:|---:|
| 仅过滤 | 3/120 | 96/120 | 104/120 | 3/120 | 2.5 | 0/120 |
| 逐窗扫描 | 120/120 | 120/120 | 120/120 | 120/120 | 0 | 120/120 |
| 索引修复 | 120/120 | 120/120 | 120/120 | 120/120 | 0 | 120/120 |

协议要求索引修复每步均与重建联合一致，首删重读位置占比的中位数严格低于 10%（图 4c 虚线）。首删发生 1,199 次绑定变化，覆盖 120/120 条流。其中 1,036 次找到替补，覆盖 117/120 条流。逐窗扫描与索引修复的重读位置中位数分别为 11.23% 和 2.34%，P95 分别为 12.11% 和 2.73%，索引法最大值为 2.93%。以全流逐窗扫描的位置数为分母，按仅计存活检查和计入墓碑跳过两种口径，逐窗扫描的检查比中位数为 2.991% / 3.088%，索引修复为 0.091% / 0.185%。两种口径均不含反向指针遍历。

![图 4　状态恢复、撤回耗时及第一步和第三步重读占比](figures/fig4_exact_unlearning.png)

### 5.3 端到端真实问答

使用 `deepseek-v4-flash`、温度 0、JSON 模式，将同一批 288 道问题及各自的 4 条检索记录送入模型，不发送金标、覆盖标签或方法名。关系记录给出首末日期及活跃报告数。Flat 要求据证回答限制码，Epistemic 另要求逐环核验，最初版本须有第 1 天证据，当前版本至少有 5 条报告。严格提示使用了已知的合成采样规则，适用范围限于该任务。

**表 3　确定性规则自动评分，未开展人工盲审，`human_fmr = null`。** 四类探针各 72 题，表内列命中数。合法 JSON 须含状态、答案和引用数组。精确答对要求 SUPPORTED 且限制码去除首尾空白、忽略大小写后相等。条件精确率仅以 SUPPORTED 为分母。缺链题中，INSUFFICIENT 且答案为空值算拒答，断言均计无支持，断言且答错才算规则误记。零分母未定义。越界检查只核对 16 位十六进制原始 ID 是否属于上下文，不能验证语义支持。

| 配置 | 一跳当前 | 二跳当前 | 一跳最初 | 二跳撤回 | 总体 | 条件精确率 |
|---|---:|---:|---:|---:|---:|---:|
| NC + Flat | 70 | 0 | 59 | 0 | 129/288 | 129/129 |
| GC-Latest1 + Flat | 50 | 50 | 57 | 9 | 166/288 | 166/192 |
| GC-NoTime + Flat | 70 | 71 | 9 | 14 | 164/288 | 164/164 |
| GC-Filter + Flat | 71 | 71 | 53 | 0 | 195/288 | 195/195 |
| GC + Flat | 70 | 71 | 57 | 14 | 212/288 | 212/212 |
| GC + Epistemic | 62 | 61 | 71 | 17 | 211/288 | 211/211 |

| 配置 | 缺链拒答 | 规则误记 | 无支持断言 | 完整链拒答 |
|---|---:|---:|---:|---:|
| NC + Flat | 144/144 | 0/144 | 0/144 | 13/144 |
| GC-Latest1 + Flat | 69/97 | 26/97 | 27/97 | 22/191 |
| GC-NoTime + Flat | 94/95 | 0/95 | 0/95 | 24/193 |
| GC-Filter + Flat | 72/73 | 0/73 | 1/73 | 19/215 |
| GC + Flat | 47/48 | 0/48 | 1/48 | 24/240 |
| GC + Epistemic | 48/48 | 0/48 | 0/48 | 13/240 |

| 配置 | 解析失败 | 越界样本 | 越界条目 |
|---|---:|---:|---:|
| NC + Flat | 2/288 | 0/288 | 0/375 |
| GC-Latest1 + Flat | 5/288 | 0/288 | 0/624 |
| GC-NoTime + Flat | 6/288 | 0/288 | 0/551 |
| GC-Filter + Flat | 2/288 | 0/288 | 0/613 |
| GC + Flat | 5/288 | 0/288 | 0/683 |
| GC + Epistemic | 16/288 | 0/288 | 0/722 |

![图 5　分探针精确准确率和提示护栏的拒答、误记权衡](figures/fig5_llm_qa.png)

GC + Flat 答对 212/288（73.61%）。对 NC、Filter、NoTime、Latest1 的 Flat 配置，准确率分别提高 28.82、5.90、16.67、15.97 个百分点。24 簇配对 bootstrap 的 95% 区间依次为 [26.04, 31.60]、[3.13, 9.03]、[16.67, 16.67]、[10.76, 21.18]。双侧精确符号翻转、四项比较单独组成一个 Holm 校正族，校正后 $p$ 依次为 $4.77\times10^{-7}$、 $4.88\times10^{-4}$、 $4.77\times10^{-7}$、 $6.10\times10^{-5}$。NoTime 每簇少答对两题，主要表现为拒答。Latest1 在缺链题上出现 26/97 的规则误记。

完整链中两种 GC 提示均答对 211/240。严格提示使完整链拒答从 24 次降到 13 次，解析失败从 5 次增至 16 次。缺链拒答从 47/48 升至 48/48，两者规则误记均为 0/48。Flat 在缺观测记录的最初版本题上仍答对限制码，因而总体比 Epistemic 的 211/288 多答对一题。

按模型、温度、提示词和载荷摘要去重，1,728 个案例实际请求 939 次，输入 387,987、输出 401,416，合计 789,403 tokens。23 个去重响应无法解析，全部用满 2,048 个输出 token，其中 21 个返回空内容。解析失败保留在准确率分母内，不算拒答。离线确定性只覆盖冻结响应的重放，不能保证未来云端返回相同内容。

## 6. 结论与局限性

固定候选窗与独立全序下，索引修复逐步重现了全重建结果。候选窗口若随墓碑压缩，或实体间存在互斥、传递共指，可能需要传播更新或重建。任意精度整数的位宽取决于活跃贡献规模。受控检索受入口排名与多数约束影响，自然对话只有六簇。问答只测一个模型。逻辑撤回不代表已从备份、向量缓存或云端日志中物理擦除数据。

## 参考文献

- Lucas Bourtoule, Varun Chandrasekaran, Christopher A. Choquette-Choo, Hengrui Jia, Adelin Travers, Baiwu Zhang, David Lie, and Nicolas Papernot. Machine unlearning. In Proceedings of the 2021 IEEE Symposium on Security and Privacy (SP), pages 141--159, 2021. [DOI](https://doi.org/10.1109/SP40001.2021.00019).

- Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, and Deshraj Yadav. Mem0: Building production-ready AI agents with scalable long-term memory. arXiv preprint arXiv:2504.19413, 2025.

- Allan M. Collins and Elizabeth F. Loftus. A spreading-activation theory of semantic processing. Psychological Review, 82 (6): 407--428, 1975. [DOI](https://doi.org/10.1037/0033-295X.82.6.407).

- Gordon V. Cormack, Charles L. A. Clarke, and Stefan Buettcher. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. In Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR), pages 758--759, 2009. [DOI](https://doi.org/10.1145/1571941.1572114).

- Mayur Datar, Aristides Gionis, Piotr Indyk, and Rajeev Motwani. Maintaining stream statistics over sliding windows. SIAM Journal on Computing, 31 (6): 1794--1813, 2002. [DOI](https://doi.org/10.1137/S0097539701398363).

- Shen Dong, Shaochen Xu, Pengfei He, Yige Li, Jiliang Tang, Tianming Liu, Hui Liu, and Zhen Xiang. Memory injection attacks on LLM agents via query-only interaction. In Advances in Neural Information Processing Systems (NeurIPS), volume 38, 2025. URL [会议记录](https://neurips.cc/virtual/2025/poster/118152).

- Darren Edge, Ha Trinh, Newman Cheng, Joshua Bradley, Alex Chao, Apurva Mody, Steven Truitt, Dasha Metropolitansky, Robert Osazuwa Ness, and Jonathan Larson. From local to global: A graph RAG approach to query-focused summarization. arXiv preprint arXiv:2404.16130, 2024.

- Bradley Efron. Bootstrap methods: Another look at the jackknife. The Annals of Statistics, 7 (1): 1--26, 1979. [DOI](https://doi.org/10.1214/aos/1176344552).

- Todd J. Green, Grigoris Karvounarakis, and Val Tannen. Provenance semirings. In Proceedings of the 26th ACM SIGMOD-SIGACT-SIGART Symposium on Principles of Database Systems, pages 31--40, 2007. [DOI](https://doi.org/10.1145/1265530.1265535).

- Ashish Gupta, Inderpal Singh Mumick, and V. S. Subrahmanian. Maintaining views incrementally. In Proceedings of the ACM SIGMOD International Conference on Management of Data, pages 157--166, 1993. [DOI](https://doi.org/10.1145/170035.170066).

- Bernal Jiménez Gutiérrez, Yiheng Shu, Yu Gu, Michihiro Yasunaga, and Yu Su. HippoRAG: Neurobiologically inspired long-term memory for large language models. In Advances in Neural Information Processing Systems (NeurIPS), volume 37, pages 59532--59569, 2024. [DOI](https://doi.org/10.52202/079017-1902).

- Donald Olding Hebb. The Organization of Behavior: A Neuropsychological Theory. John Wiley & Sons, New York, 1949.

- Sture Holm. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6 (2): 65--70, 1979.

- Hanqi Jiang, Junhao Chen, Yi Pan, Ling Chen, Weihang You, Yifan Zhou, Ruidong Zhang, Yohannes Abate, and Tianming Liu. Synapse: Empowering LLM agents with episodic-semantic memory via spreading activation. In Findings of the Association for Computational Linguistics: ACL 2026, pages 22020--22036, 2026. [DOI](https://doi.org/10.18653/v1/2026.findings-acl.1108).

- Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela. Retrieval-augmented generation for knowledge-intensive NLP tasks. In Advances in Neural Information Processing Systems (NeurIPS), volume 33, pages 9459--9474, 2020.

- Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov, Mohit Bansal, Francesco Barbieri, and Yuwei Fang. Evaluating very long-term conversational memory of LLM agents. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 13851--13870, 2024. [DOI](https://doi.org/10.18653/v1/2024.acl-long.747).

- Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. MemGPT: Towards LLMs as operating systems. arXiv preprint arXiv:2310.08560, 2023.

- Lawrence Page, Sergey Brin, Rajeev Motwani, and Terry Winograd. The PageRank citation ranking: Bringing order to the web. Technical Report 1999-66, Stanford InfoLab, 1999.

- Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, and Daniel Chalef. Zep: A temporal knowledge graph architecture for agent memory. arXiv preprint arXiv:2501.13956, 2025.

- Stephen Robertson and Hugo Zaragoza. The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval, 3 (4): 333--389, 2009. [DOI](https://doi.org/10.1561/1500000019).

- Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, and Dong Yu. LongMemEval: Benchmarking chat assistants on long-term interactive memory. In Proceedings of the Thirteenth International Conference on Learning Representations (ICLR), 2025.

- Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, and Yongfeng Zhang. A-Mem: Agentic memory for LLM agents. In Advances in Neural Information Processing Systems (NeurIPS), volume 38, 2025. URL [会议记录](https://neurips.cc/virtual/2025/poster/119020).

- Jinchang Zhu, Jindong Li, Cheng Zhang, Jiahong Liu, and Menglin Yang. HeLa-Mem: Hebbian learning and associative memory for LLM agents. In Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 13757--13769, 2026. [DOI](https://doi.org/10.18653/v1/2026.acl-long.625).

<a id="appendix-a"></a>
## 附录 A　证明与反例

**命题 1。** 对共同检索与未共同检索两种结果按其条件概率取期望，减去当前权重得到截断漂移式。连续性与四点异号保证三个区间各有根。若各区间根唯一、横截且避开折点， $p$ 在各根处可微，则外侧根的漂移导数为负，中根的导数为正。两个更新分支均单调且共同检索分支较高，因而当 $p$ 非减时，均值映射也非减。高权区内每步未命中的条件概率至少为 $\delta$，每个长度为 $m$ 的区块至少以 $\delta^m$ 的概率退出。对区块归纳后对尾概率求和即得期望上界。

**命题 2。** 若两个非零非负行的归一化结果相同，则二者比例等于其一范数之比。反向结论由消去正比例因子得出。对混合行的分式应用商法则得到正文导数，所有分子同时为零当且仅当结构分量和可塑分量归一化后相同。

**定理 1。** 整数加法允许精确抵消，单调游标使每个过期项最多被扣除一次。对任一位置，若原赢家仍存活，固定全序保证删除其他候选不会改变赢家。原候选为空的位置仍为空。因而只需对原赢家被撤回的位置寻找首个存活替补，再更新贡献即可逐项匹配全量重建。

**适用边界。** 若窗口只计最近两个存活声明，删除最近声明可能使更早的高分候选进入窗口。若两个槽位要求实体互异，第一槽的替补可能占据第二槽的原赢家。若第二个提及依赖第一个提及的指代结果，修改前者可沿共指链传播。这三种情形均可能需要额外依赖传播或重建。详见[英文版附录 A](../output/pdf/AME-Chen-Yu.pdf)。

## 附录 B　复现命令与校验摘要

[公开仓库](../README.zh-CN.md)提供代码、汇总指标和可独立运行的索引修复实验。下列完整重放还需未随仓库分发的冻结输入、缓存及实验归档。排版包只含论文源文件和所需图表。使用仓库的 `docs/longitudinal-v4-unified-lock.json`、两套冻结向量及问答输入、缓存和清单。仅在尚无协议锁的新副本中先运行 `python -B -m ame.longitudinal_v4_unified lock`。以下重放命令使用全新目录。论文脚本从已归档的主运行与重放目录取数。重新制包时，在最后的校验前运行 pdfLaTeX、BibTeX、两遍 pdfLaTeX 及 `python -B paper/scripts/package_arxiv.py`。

~~~shell
python -B -m ame.longitudinal_v4_unified run --output results/verify-core
python -B -m ame.longitudinal_v4_llm run --provider offline \
  --replay results/longitudinal-v4-unified-llm/inputs.json --output results/verify-qa
python -B paper/scripts/extract_paper_data.py
python -B paper/scripts/generate_figures.py
python -B paper/scripts/verify_paper_numbers.py
~~~

如需重新采集，在另行授权后使用新目录运行 `python -B -m ame.longitudinal_v4_llm run --provider cloud --source results/verify-core --output results/new-qa`。

以下依次为协议锁、主运行清单和问答清单的 SHA-256。两份独立重放清单均与对应原件逐字节相同，计时不计入确定性清单。

~~~text
73fa696668b0f82c56bca15eeedd6f17a653346f3775559e02904d655ba7307c
eb45a1657c9e3e5a6f4f3c7013625f0ab4143262010142b0a65711ea1993520c
6d7c2bd54ffaa8b49e0d9ae31717e08b5fb1b1d95a604891a4a710cc97b35039
~~~
