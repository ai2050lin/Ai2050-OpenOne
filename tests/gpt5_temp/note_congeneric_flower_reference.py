"""Append this verified run to the GPT5 research memo; prevent accidental re-append."""
from research_memo import MEMO, append_record
from datetime import datetime
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'tests/gpt5/result/flower_species_colour_v1/congeneric-alias-card'
def read(p):return json.loads(p.read_bytes())


def append():
    p=read(OUT/'verified-receipt.json');s=read(OUT/'order-audit/closeout.json')
    v=read(OUT/'native-verification.json');cleanup=read(OUT/'cleanup.json')
    assert v['measured']==1056 and v['edited_inputs']==0 and v['displayed_values']==101376
    marker='## Phase 3143: '
    title=marker+'同属实物的双名、无辅助花色与题面顺序 ['
    date=datetime.now().strftime('%Y-%m-%d %H:%M')
    note=f"""

{title}{date}]

**问题与冻结。** 在本地 Qwen3-14B 原始 BF16 快照上，固定同属、同一部位和两种已核实的不同花色，分别问模型是否认识物种、能否不借助色词说出花色、能否使用正确的上文索引。用 USDA PLANTS 学名和唯一俗名交叉对应 Katori/Oguro 的物种花色，至少两来源一致。排除以前使用或预留的属及明显色词提示。查正式中心并校验四个父运行，在 154 个候选属中按冻结规则选 48 个。发现和留出各 24 属，每属两个物种，冻结 2,112 道独立会话原题。学名、俗名、物种行、颜色顺序和是否遮键分别记录。768 对查表材料的原始 token 逐一核对，真键与 X/X 只在两个位置不同。

**实际结果。** 发现 1,056 题完成；留出 1,056 题因预注册门未过封存。192/192 个辨名回答格式正确，3/24 属在双方向、双选项顺序、双物种的 8 题均正确，拼写三元组基线为 1/24。仅给学名时 21/48 命中，但同属双中只有 1/24，20/24 属对两种植物输出同一个词；仅给俗名 12/48 命中、2/24 双中。就辨名通过的 3 属单独统计，两种名字条件的同属双中都是 0/3。Vicia cracca 参考紫、Vicia faba 参考白，模型只看学名时都给 purple；两种木兰的白、黄均能正确产出。

**索引和顺序。** 学名查真键在四种布局上分别正确 48、33、35、48 / 48，同属双中 24、9、11、24 / 24。真键较遮键平均提升 31.25 个百分点（按属重采样 99% 区间 25.52 至 36.98），但两种顺序冲突布局的正确率和双中比例未达标；俗名路线还有能辨名的属过少。额外的 CPU 顺序检验在读取答案前经正式中心预冻结，以相同的原生输出复算。设 A 为完整词和自然结束均正确的比例。相同/相反行序下，遮键 A 为 93/96、11/96，真键为 96/96、68/96。差中差 (A遮同−A遮逆)−(A真同−A真逆)=0.5625，99% 属级区间 [0.40625,0.69792]（四舍五入）。顺序差为发现样本诊断，独立新属未检验。查表答对可同时受到行序和索引的贡献。

**电路与理论。** 本轮测到了每个已运行输入末 token 的完整 B39 G/U/A 和写入前后残差。Aᵢ=SiLU(Gᵢ)Uᵢ，写入项为 Aᵢ Wdown[:,i]。3D 中冻结的 32 个原生单元与全宽原场逐一对照 101,376 个数值；浏览器实测 G/U/A、锁定色标、原值点选、未执行和空查询。因查表门未过，本轮没有执行 B26/H36 键权交换或 B39 恢复。此前 39 个常见绿灰物类上已验证末层成组干预及 78/78 精确恢复；该结论的适用范围仍限于对应模型和命名任务。十万级物种资料可预测颜色分布。单张资料卡上的颜色正确率不能区分熟悉物种、索引服从和同序抄色，更不能由一个颜色词倒推出一个物种知识神经元。

**研究增量与下一阶段。** 这次把同属辨名、无提示取色、同字数双键操纵和行序冲突接到同一套现实参照。主要局限包括模式花色未覆盖每个实际个体、资料来源相关、俗名熟悉度有限、任务仅一种语言、两候选色已经写在查表题面。下一步在熟悉可辨且真实状态可核查的物品上，固定名称和部位，研究成熟前后等状态变化；配不变色物品，在新家族和两种问法上区分物类先验、状态线索和实体特有的信息，由过门行为追到 QK 选择、VO 写入及 B39 或残差旁路。检索旧花果和物品结果后冻结材料，避免用同一批困难学名继续试探。

**复核。** 主运行 {p['run']}，{p['artifacts']} 件，回执 {p['receipt']}；顺序复算 {s['run']}，{s['artifacts']} 件，回执 {s['receipt']}。均验证中心回执及全部上传对象的实际字节，科学审查状态 {p['evidence']}、{s['evidence']}。原有物品索引文件哈希保持不变，新增 96 个物种的名字与 2,112 道冻结题之间的可查询索引；实测与封存、部件、输入位置和原场文件行分别可追。sweetbay 和 Magnolia virginiana 均对到 22 条实测，Japanese jasmine 对到 22 条封存题，hill 仍可查到原有的干预读数。采集入口为 tests/gpt5/congeneric_flower_reference.py，正式包装器 run_routine_test.py，检验 congeneric_flower_order_audit.py，浏览器 test_object_color_source_view.cjs，原场重查 close_congeneric_flower_reference.py。索引首次替换因 Windows 打开句柄报错，显式关闭后重建，两次数据库 SHA-256 相同。保留源表、正式包、原场、失败与未测原因。收尾清理本次索引重复副本 {cleanup['duplicate_bytes']:,} 字节和 {len(cleanup['empty_directories'])} 个空目录。

[系统结果与逐格数字](../../../tests/gpt5/result/flower_species_colour_v1/congeneric-alias-card/同属植物辨名和花色查表-结果.md) · [逐题 3D](../../../tests/gpt5/result/routine-work/run-5pdupgy3/object-source-3d.html) · [颜色实体总索引](../../../tests/gpt5/result/flower_species_colour_v1/object-colour.sqlite3)
"""
    append_record(note, p['receipt'])
    assert s['receipt'] in MEMO.read_text('utf8')
    print(title+date+']',flush=True)

if __name__=='__main__':append()
