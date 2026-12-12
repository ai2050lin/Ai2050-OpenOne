# P6o 预注册：cat 位 L2 早峰来源——bare embedding 类几何 vs 上下文计算

## Phase 3923 · 背景与动机
- P6f：cat 位类几何双峰（L2=0.9275 峰 → L16=0.6775 谷 → L30=0.9074 回升 → L38=0.868 落）；
  实体位剖面 L2=0.378 → L38=0.511 缓爬（P6c 材料族）。
- P6j：L24-32 回升=镜像副现象（BACKFLOW-EPIPHENOMENAL）。
- 待解：**L2 早峰从哪来**——token embedding 本身的类几何（遗传）还是前 2 层计算产物？
  以及谷（L14-18）是否=词类抑制把嵌入几何主动抹到 bare 之下。

## 设计（无 forward，一次模型加载读 embedding 表）
- 材料：P6c（词表 A）与 P6h（词表 B）双词表 bare embedding：
  ①64 实体词（多 token 取 mean）→ r_bare_ent vs l1_labels；
  ②16 类词 → r_bare_cat vs l1_labels（cat 词自带标签）。
- 冻结对照：P6f cat 剖面（r_cat 19 层）、P6c/P6h ent 剖面（r_scan）、P6c/P6h θ 判决。
- r 计算与冻结协议同款（r_between，质心类间区分度）。

## 判决门（先固定后跑，描述性对照——无置换检验）
- **v2 修订（freeze2，smoke 后）**：r_between=eta-squared；16 类词对 16 个 l1 标签
  （每类 1 点）平凡完美 1.0，无信息量。cat bare 检验改组级口径（16 类词 4 组标签），
  与 P6f l1 级剖面仅作方向性对照（跨标签集不作正式门）。
1. cat 早峰：CAT-GROUP-BARE-HIGH（组级 bare cat r ≥ 0.9275，方向性支持嵌入遗传）/
   CAT-GROUP-BARE-LOW。
2. 谷：组级 bare 作参考值（SEE-GROUP-BARE-REF）——l1 级门因平凡性问题撤销。
3. VOCAB-BARE-DIFF：r_bare_ent(A) − r_bare_ent(B) ≥ 0.05 → 词表 bare 差异可见；
   |dv|<0.02 → BARE-NULL；dv<0 → **BARE-REVERSED**（显著族 A 的 bare 实体类几何反而
   更低——词表效应非 bare 类几何，P6l/P6m 归因须修正表述）。
4. EARLY-ENT：r_bare_ent(A) ≥ r_ent[L2]=0.3783 → EARLY-ENT-EMBED；否则
   EARLY-ENT-COMPUTED（前 2 层计算增强类几何）。

## 意义
- EARLY-PEAK-EMBED + SUPPRESSION-ERASES → cat 双峰完整叙事：**嵌入遗传早峰 → 词类抑制
  抹除至 bare 下 → 检索域重建镜像回升（P6j 副现象）**——双峰三段全部机制化。
- VOCAB-BARE-DIFF → P6l/P6m 词表归因落点到输入嵌入几何（「词表嵌入几何」从假说变测量）；
  BARE-NULL → 词表效应在计算期生成（嵌入本身无差，如分词长度/组合效应），归因需修正。

## 附注
- r_bare 用词表原词（不含 fewshot/prompt 上下文）；实体词多 token mean 的口径与
  entity_mean（span token mean）一致。
- bare 无位置/上下文，无 packet 宽度问题。
- 复用 p6c.GROUPS/p6h.GROUPS/p6a.r_between + Engine embed_tokens。
