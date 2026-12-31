# P4767 · 末位自读与格式竞争

[Llama 节点与边](llama.json) · [报告](../../../../tests/gpt5/result/p4767/README.md) · [逐层投影](../../../../tests/gpt5/result/p4767/projection.csv) · [图示](../../../../tests/gpt5/result/p4767/paths.png)

- 沿用 P4766 的 B31/U4790 和 U5099。负号随 Up 和格式改变。末位 B30/MLP 输出影响 B31/H14，后者读取本步末位并有补偿作用。头内逐位置切断为固定选择权重的 V 干预。
- 关闭上游再补两个单元的真值，无法解释大部分首选变化。无其他模型新增实测。版本沿 parent 查旧版，不改原单元编号。
- 运行 `python tests/gpt5/p4767_lookup.py 732 B31/H14` 对照 733。预测按词形、词嵌入、hs[8]、hs[14] 排列，向量依次为两个 Gate、两个 Up、两个乘积、空格分差、空格及数字1的 log p。来源质量按 BOS、物名、其余、末位排列。
