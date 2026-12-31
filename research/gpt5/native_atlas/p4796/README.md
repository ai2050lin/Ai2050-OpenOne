# P4796 · GLM 同色物体、跨名称与部位选择

[研究报告](../../../../tests/gpt5/result/p4796/README.md) · [原生响应图](../../../../tests/gpt5/result/p4796/identity.png) · [供体与分支](../../../../tests/gpt5/result/p4796/short/test.json)

本地 GLM-4-9B-Chat-HF。物体、名称和生成位置均记录在案。原生层、头、单元及位置从 0 起。严格双问主检没有合格物体，结果限于探索性因果诊断。

### 外部知识和实际生成

- [自然题与回答](natural.csv)与[配对资格](funnel.csv)。plain 是常规三式，short 是后加的英文短答三式，seq 只在各自批次内唯一。series 1 为中文名，2 为英语异写或别称，3 为暂定学名。common 0 为模型回答皮色相同、肉色不同，1 相反。reverse 指供体与接收名称方向倒转。严格资格额外要求标签吻合、无直接色词、无物名片交集等，未独立核验全部物种或实物色。
- [分支实答](responses.csv)、[皮肉合并](paired_answers.csv)、[成对计数](paired.csv)、[分母及救援](summary.csv)。main1 是主方向每物首个可用问法，all 是主方向含第二问，clean 是主方向单问严格子集，lossDist 限肉色阻断后明确换色。首次和另问保留同一个错误物体。held 以完整回答出现单一原色判定，exact 要求还原全部原序列，二者不可混用。
- [固定原始供体](fixed.csv)、[同物两部位](fixedPairs.csv)、[迁移统计](fixedSummary.csv)。追加诊断原先的 38 组，英语原物、中文真名、中文错物各固定首问皮色输入的名段 V。source 是供体在合并序列中的编号。接收者 originalSeq 对应 natural.csv 原批次编号，new 仅代表其他题面，不代表未曝光锁箱。双部位统计仅含两个部位都可比较的问法。

### 内部原生路径

- [逐片注意力](pieces.csv)、[同一名段跨部位对照](sameprefix.csv)、[四头写入来源](sources.csv)。B26 H15、6、9、12 同属第 0 个 KV 组；同层对照 H7、4、2、23。a 和 m 分别为注意力与 MLP，数字 0、8、14 标记三段起始层。Share 是对四头联合物名写入的有符号投影系数，可能为负，不能当因果份额。writeRatio 在 O 之前计算，分母取皮色问题的联合读出范数。origin.npz 的 pieces 按 mask 为真的位置顺序保存。trace.npz 的 selection、sharedV 记录修改前的头内量，在 only 分支已包含较早层阻断的影响。
- [原生单元](units.csv)、[SiLU 后 Gate、Up 与乘积](nodes.csv)、[两群联合响应](joint.csv)。B36 沿用 P4792，B38 由 P4795 非水果回答选 32 个并配活跃度对照。记录修改前实际值，颜色组按自然回答选择。minus 在四头救援后撤群，plus 在多层名段阻断后补群。interaction 是联合操作的首片分差减两个单操作再加原背景，不代表语义本身。
- natural 原样，erase 撤 B14–35 直接物名项，only 仅恢复 B26 四头，onlyCtrl 等幅恢复同层对照。alias、wrong 在这个受损背景分别由真名、错物提供等幅 V/O，altControl、wrongControl 作用于对照头。allAlias、allWrong 为全窗口供体原幅替换。noEarly、noMiddle、noLate 在四头中分别去掉三段来源，fineEarly、fineMid、fineLate 另配平 O 后总幅。noMLP 和 noAttention 去掉各自来源，追加实验的 normMLP、normAttention 再配平。均保留其他通道和名段 RMS 工作点。

重点回查 short #1136、#1137 大蕉，#117 芒果反例。不要将主方向的 40 组问法当成 40 个独立物种，供体也重复使用。
