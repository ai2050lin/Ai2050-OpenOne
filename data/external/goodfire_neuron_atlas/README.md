# Goodfire 神经元图谱 · 本地数据

这份数据对应 Goodfire 在 **Qwen3.6-35B-A3B** 上发布的神经元正负极图谱。用层号、专家号、专家内部的神经元号和正负极可以定位一条记录。短标签由 Goodfire 自动生成，适合用来找研究候选。坐标来自标签文本的二维布局；两个点靠近表示描述相似。[原始地图](https://www.goodfire.com/research/public_neuron_atlas/all_labels) · [研究论文](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)

本地核验覆盖 **40 层、10,240 个专家、5,242,880 个神经元**。两极共 10,485,760 个位置，其中 10,169,256 个有标签和地图坐标，316,504 个的原标签为空。地图可打开 2,930 份深度研究卡。原始数据约 9.345 GB，SQLite 约 5.957 GB。全部 15,129 个源文件均已按本地采集清单复核。

## 查一条记录

在研究工作台的「模型分析」中选择 **Qwen3.6-35B-A3B · 3D / Goodfire**。35B 和 14B 共用模型选择器、三维画布、视角及控制台。进入 35B 后先显示 40 层总览，点一层会在层塔旁展开该层的 256 个路由专家，再点专家格可展开它的 512 个神经元。虚线连接所选对象与局部放大区域。点击搜索结果会在同一场景展开到对应极，选择「全层概览」或「收起 E…」可逐级返回。每个神经元的正、负极各占一格，点击任一格可对照两极标签并展开已有的「深度研究卡」。蓝色深浅表示标签覆盖，绿色标出有研究卡的位置，橙色标出当前搜索命中。层塔展示文本模型结构，颜色来自本地公开注释。[官方模型配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json)

可以按标签搜索，也可以直接填写层、专家和神经元编号定位。关键词按官方倒排索引匹配完整词，多词取交集。三维模型按原生编号汇总全部索引命中。层板前缘的橙线按该层命中数相对最高层缩放，展开层或专家后，橙色落在对应的专家格和正负极格上。切换到「标签语义地图」可查看最多 480 个横跨结果集的代表点和本页命中。对于上游省略倒排列表的高频词，两种视图均标记本页命中。切换视图和刷新页面都保留所选极。

在仓库根目录运行。第一条取一个有公开深度研究的负极，第二条在第 4 层按英文标签找含有 `color` 的前五条记录。结果按原生 ID 排序。查询离线运行。

```powershell
.\.venv\Scripts\python.exe -X utf8 tools/import_goodfire_atlas.py query --id L4_E1_N177__neg
.\.venv\Scripts\python.exe -X utf8 tools/import_goodfire_atlas.py query --text color --layer 4 --limit 5
```

也可以用 SQLite 打开 [atlas.sqlite](2026-11-09-082204/atlas.sqlite)。下列查询同时读出一个神经元的两极。

```sql
SELECT pid, layer, expert, neuron, pole, label, tags, xq, yq, fine_region
FROM poles
WHERE pid BETWEEN 1049954 AND 1049955
ORDER BY pid;
```

## 数据在哪里

| 路径或表 | 内容 |
| --- | --- |
| [manifest.json](2026-11-09-082204/manifest.json) | 固定发布地址、采集时间和逐文件清单。每项包含相对地址、解码后的字节数、SHA-256 和服务器返回的 ETag。 |
| [原始专家记录](2026-11-09-082204/raw/label_atlas_data/experts/) | 每个专家一个 UTF-8 JSON，保留原标签、两极标记、近邻、专家摘要及主题。按 `L{层}_E{专家}.json` 定位。 |
| [原始地图](2026-11-09-082204/raw/label_atlas_data/map/) | 地图元数据、三级区域、全量地图分块、概览点、公开深度研究点覆盖层。 |
| [公开详情](2026-11-09-082204/raw/ns11_pages/data/) | 地图覆盖层中可点开的研究卡，每个公开极一份原始 JSON。可按 `L4_E1_N177__neg.json` 这样的名称访问。 |
| [原始搜索索引](2026-11-09-082204/raw/label_atlas_data/search/) | 网页使用的 1,024 个二进制倒排索引分桶，保留词频及官方提供的极编号列表。 |
| `poles` | 每个原生极位置一行，包含原始标签、标记数组的 JSON 文本、地图量化坐标及细区域索引。原始空标签照存；没有地图点时坐标和区域为 SQL `NULL`。 |
| `experts`、`families` | 专家的原生地址、专家摘要及其主题家族，可追溯完整源分片。 |
| `regions` | 地图区域按 `fine → mid → top` 查父级；主键为层级与该层内的区域 ID。 |
| `investigations` | 公开深度研究极、详情路径及其覆盖层的原始坐标和区域。 |
| `metadata` | 模型、来源、静态资源版本和地图边界。 |

**地址与坐标。** 原生编号从 0 开始。在本版本中，若层、专家、神经元、极分别为 `L,E,N,s`，则 `pid = 2 × (512 × (256 × L + E) + N) + s`，正极 `s=0`，负极 `s=1`。SQLite 的 `xq,yq` 保留 16 位无符号量化值。显示值按各轴独立换算，如 `x = xmin + xq × (xmax − xmin) / 65535`。地图坐标与模型 HiddenState 坐标属于不同空间。与项目内 Qwen3-4B、Qwen3-14B 或 GLM 的候选单元建立功能对应关系，需要对各模型分别取证。

**原始分片。** `neurons` 中每行为 `[N, 正极标签, 正极标记, 负极标签, 负极标记, 深度标记]`。专家分片中的 `nn` 按神经元号和极索引查询，其元素为 `[邻居 pid, 相似度 × 1000 的整数]`。近邻描述的是标签语义。可用的深度详情以 `deep-public-v1.bin` 列出的身份为准。本地关键词查询直接读取 SQLite 中的标签原文，按子串匹配。

## 恢复与核验

快照固定为静态目录 `2026-11-09-082204` 中的 `label_atlas-all-labels-v12.html` 所用数据。只读取该页面公开引用的资源。完整源数据与 SQLite 留在项目盘，Git 记录导入代码和来源清单。此次查阅的图谱入口及研究页没有给出这份标签集的明确再分发许可。来源归属为 Goodfire。[官方交互资源](https://static.goodfire.ai/neuron-atlas/2026-11-09-082204/label_atlas-all-labels-v12.html)

```powershell
.\.venv\Scripts\python.exe -B -u tools/import_goodfire_atlas.py download
.\.venv\Scripts\python.exe -B -u tools/import_goodfire_atlas.py build
.\.venv\Scripts\python.exe -B tests/gpt5/verify_goodfire_public_atlas.py
```

`download` 支持断点续传。已有文件按本地 SHA-256 复核；有固定清单时，新下载的内容也要匹配该清单。`build` 离线逐件核对来源、检查原生索引和二进制点的对应关系，生成数据库。[全量核验报告](../../../tests/gpt5/result/goodfire_public_neuron_atlas/verification.json) · [离线读回复核](../../../tests/gpt5/result/goodfire_public_neuron_atlas/readback.json)
