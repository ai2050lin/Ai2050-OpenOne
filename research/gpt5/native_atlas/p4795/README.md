# P4795 · GLM 物名读取与水果颜色竞争

[实验、实测例与局限](../../../../tests/gpt5/result/p4795/README.md) · [静态图](../../../../tests/gpt5/result/p4795/route.png) · [原始记录](../../../../tests/gpt5/result/p4795/case_results.jsonl)

原生索引全部从 0 起。以 seq 连接自然问题，以 case、arm 连接干预。相同受体的两问不独立。适用范围只有 GLM-4-9B-Chat-HF 本地快照，干预仅在回答首个被识别的颜色词之前的最后位置。完整回答包含此前自然生成的前文。

### 从输入到具体词

- [资格](qualification.csv)与[自然回答](natural.csv)记录旧曝光、标签与模型实答。hs[0/8/14/36]、逐头物名份额及写入范数在 base/trace.npz，B36/B38 对齐位置以 base/nodes36.npz、nodes38.npz 为准，at<0 的颜色空槽不计为实际零值。
- [全头与任务](field.csv)为自然提问末位的跨类和跨属性读数。[冻结评分](heads.csv)的六格顺序为水果三种问法、非水果三种问法。B26 H15、6、9、12 为条件性救援候选，H7、4、2、23 为对照。不是已证实的专属通道。
- [颜色原生群](units.csv)按 P4792 的 B36 真实索引保存，每色 32 单元与 32 对照。八组并集 226 个候选，第一位代表为黑 435、棕 2226、灰 11625、绿 11293、橙 11172、红 2145、白 13001、黄 139。[逐单元响应](nodes.csv)是部分上游操作之后、修改前的 SiLU(Gate)、Up 与乘积。全部分支见 route 和 extra 的 trace.npz，cells 的列顺序按原问题的颜色组，不表示语义专属。
- [逐分支](responses.csv)与[改变原句的分支](review.csv)记录全词表竞争、供体、已生成前文及后续贪心回答。row 是主实验后拼接补测的行号。target 是原首片，second 是最强的非目标候选分数，margin 是前者减后者。held 是原单色仍出现，other 是另一单色，unclear、missing、limit 分列。以 #12 蔓越莓与 #266 面包果比较成功和失败。
- [计数](counts.csv)、[救援条件分母](rescue.csv)、[配对检验](paired.csv)、[两问](twoForms.csv)、[原路径与阻断](cross.csv)、[补测逐条](matched.csv)、[分差交互](bridge.csv)、[群响应相对变化](response_shift.csv)。主检仅 fruit1 的 cut 对 match、zOff 对 zCtrl。fruit2 是第二问，fruit 是两问合计，other4 仅限制色集，不保证色频相同。重复问法汇总检验不作独立推断。

### 关键分支

natural、repeat 为原样回放。cut、match、headBack 分别撤四头、等幅对照和同物另一问补四头。erase 撤 B14–35 的物名直读，only 或 onlyCtrl 在此背景恢复对应的四头，wideBack 全窗换同物另一问。same、across、foreign 分别换同类同色、异类同色、同类异色供体。foreignCut、foreignMatch 在换异色时撤四头或等幅撤对照。onlySwap、ctrlSwap 只换候选或匹配对照头。slot、slotCut 为同物不同状态等来源。zOff、zCtrl、zBack、zSame、zOther 操作 B36 原色乘积或对照。eraseZ、cutZ、foreignZ 为补原色群真实值。补测在观察首步效果后设计，不能冒充独立验证。
