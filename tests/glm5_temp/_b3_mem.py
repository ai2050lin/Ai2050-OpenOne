import datetime
from pathlib import Path

R = Path(r'D:\AI2050\Ai2050-OpenOne\.workbuddy\memory')
NL = chr(10)
ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
day = R / '2026-12-04.md'
out = []

DAY = f"""
## 颜色线 B3 单层系数确认收官（Phase 3768，{ts}）
- 用户指令「继续完成以上任务」= 收尾登记（正式运行 02:56 结束，登记被额度 429 中断）。
- 运行 `routine-run-ib6yequn-1796371783528686300`（归档 run_id `unaided-colour-coefficient-confirm-v1`），server_verified，GPU 2763.9 s，58 包 / 1096 题 / 531 臂 / 178,350 次前向。方案 `research/gpt5/docs/COLOUR_B3_COEFFICIENT_CONFIRM_PREREG_v1.md`，脚本 `tests/gpt5/unaided_colour_coefficient_confirm.py`，结果 `tests/gpt5/result/unaided_colour_coefficient_confirm_v1/`（工作目录 `tests/gpt5/result/routine-work/run-ib6yequn` 保留，含 reproducibility.json、server-receipt.json）。
- 判决 **TECH-FAIL（正对照·供体）**：技术门全过、pc-e 过（97–100%）；res@B39 在 OLD 的 rival→rival 100%、third→rival 0%，零方差使 `effect()` 的 d 记 0、p 记 1 → 冻结规则下不过。本轮不作科学判定，未写排除集。
- 量具缺陷两处（都是我方预注册的错误）：①`effect()` 在 sd=0 时 d=0；②头检验 T-H2 写成单侧正向，机制期望是负向（OLD 实测 d −0.763）。连续两轮 TECH-FAIL 都出在判据侧。候选规则 **R-MET-49**。
- 线索：B34 单层 G⁺/G⁵ 交换 6/6 过 T-S∧T-SM（OLD d 0.81/1.02、rival→rival 34%/44%；新物体 0.47/0.60、19%/26%；新问法 0.46/0.60、15%/24%；交叉率 ≤0.4%）；持续强制到 B39 只多约 10%；层窗口由 B32–B35 收窄为 B34（B33 次，B2 的窗口是持续强制产物）；整向量 B34 d 0.94–1.08，B36/B37 ≈ 0；B34/B39 输入残差交换 98.6–100%。对齐能量：注意力 76% / MLP 24% / 词嵌入 ≈0；前 8 头 (29,14)(32,9)(28,6)(29,10)(30,5)(32,7)(32,11)+(28,8)/(27,17) 占头能量 50%；置零后本色间隔 −0.94 logit（匹配 −0.001），胜出只变 3 pp。
- 同批数据已开封：确认须换新材料（重跑 GPU 应逐值相同）。下一步（未预注册）：B4 = 判据修正（零方差护栏、头检验双侧并写明期望符号、自检含退化用例）+ 新材料 + GLM4-9B 移植升 E3。
- 备忘：`memo_phase.py` 的 next/append/check 用 `tests/glm5_temp/_b3_memo.py` 包装（标题走 UTF-8 文件，免 bash 中文乱码；输出写 `_b3_memo.txt` 再读）；正文禁带二级标题——3767 正文内的二级标题今天降为普通行，否则 check 把 3767 报成撞号。
"""

if not day.exists():
    day.write_text('# 2026-12-04 工作日志' + NL, encoding='utf-8')
    out.append('daily created')
dtxt = day.read_bytes().decode('utf-8')
if 'Phase 3768' not in dtxt:
    with open(day, 'a', encoding='utf-8', newline='') as f:
        f.write(DAY)
    out.append('daily appended')
else:
    out.append('daily already had 3768')

LINE = ('- **颜色线 B3 已收官（Phase 3768，2026-12-04）**：run `routine-run-ib6yequn-1796371783528686300` server_verified，GPU 2763.9 s；判决 **TECH-FAIL（正对照·供体）**——量具缺陷：`effect()` 在零方差时 d=0（残差交换把 98.6–100% 的行翻成供体色，却被记成不过），头检验 T-H2 符号写反；本轮不作科学判定。'
         '线索：**B34 单层** G⁺/G⁵ 交换 6/6 过门（OLD d 0.81/1.02、rival→rival 34%/44%；新物体 19%/26%；新问法 15%/24%；交叉率 ≤0.4%），持续强制只多约 10%，层窗口收窄为 B34（B33 次；B2 的 B32–B35 窗口是持续强制的产物），B36/B37 ≈ 0；B34/B39 输入残差交换 98.6–100%；B34 G⁺ 系数的对齐能量 76% 来自注意力头（前 8 头 (29,14)(32,9)(28,6)(29,10)(30,5)(32,7)(32,11) 占一半），置零后本色间隔 −0.94 logit（匹配 ≈0）但胜出只变 3 pp。'
         '同批数据已开封，确认须换新材料。下一步（未预注册）：B4 = 判据修正 + 新材料 + GLM4-9B 移植。候选规则 **R-MET-49**：判据须在退化输入（零方差/全 0/全 1）上有定义；单侧检验按机制假设写明期望符号；自检必须含退化用例。')
mem = R / 'MEMORY.md'
raw = mem.read_bytes()
bom = raw.startswith(b'\xef\xbb\xbf')
txt = raw.decode('utf-8')
if 'Phase 3768' not in txt:
    if not txt.endswith(NL):
        txt += NL
    txt += LINE + NL
    mem.write_bytes(txt.encode('utf-8'))
    out.append('MEMORY appended')
else:
    out.append('MEMORY already had 3768')
raw2 = mem.read_bytes()
out.append('MEMORY bom preserved=%s head_ok=%s has3768=%s lines=%d' % (raw2.startswith(b'\xef\xbb\xbf') == bom, not raw2.startswith(b'\xef\xbb\xbf\xef\xbb\xbf'), 'Phase 3768' in raw2.decode('utf-8'), raw2.decode('utf-8').count(NL)))
out.append('daily has3768=%s' % ('Phase 3768' in day.read_bytes().decode('utf-8')))
Path(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_b3_mem.txt').write_text(NL.join(out), encoding='utf-8')
print('done')
