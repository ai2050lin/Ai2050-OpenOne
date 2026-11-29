from research_memo import append_record
from datetime import datetime
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_competition_material import OUT
from fruit_history_sources import read
from deploy.test_archive_client import save

def main():
    ack=read(OUT/'closeout.json');w=OUT.parent/'routine-work'/ack['work'];d=read(w/'conclusion.json');qa=read(w/'component-validation.json')
    assert not ack['missing'] and read(w/'browser-check.json')['errors']==[]
    cleaned=[]
    for parent in (w/'tmp',w/'browser-tmp',OUT/'check-temp'):
        assert parent.resolve().is_relative_to(OUT.parent.resolve())
        if not parent.is_dir():continue
        for sub in sorted((p for p in parent.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):
            if not any(sub.iterdir()):sub.rmdir();cleaned.append(sub.relative_to(ROOT).as_posix())
        if not any(parent.iterdir()):parent.rmdir();cleaned.append(parent.relative_to(ROOT).as_posix())
    save(OUT/'cleanup.json',dict(empty_directories=cleaned,file_bytes_removed=0,retained='Frozen sources and inputs, complete native fields, browser replay, results, index and archive receipts.'))
    mark=datetime.now().strftime('%Y-%m-%d %H:%M');title='## Phase 3146: 真实物品的竞争颜色来自哪一行，及末层写入的作用'
    lines=[title+' ['+mark+']','','本轮针对 Qwen3-14B 的 B28/H21 冻结一项可证伪的命题。把另一品系的查询放进原题，增加竞争行的写入应比减少正确行的写入更能改变选词，即使两者写入残差的实际长度相同。对每一区域 S 计算 Δhₛ = Σⱼ∈ₛ (p交换ⱼ − p原ⱼ)Vⱼ，WₒΔhₛ 是残差方向。用正确行、竞争行、其余前缀精确分解，在同一层、同一位置和同等实际剂量对照旋转方向。两种行序与两个目标平衡行距。保存每题两份 Q、逐 token K/V、概率、128 通道、Wₒ、末层原生激活及干预后全词表首 token。','',
    '正式中心查重后，复用上一轮原题与完整果色生成，旧档案缺逐 token 原场。原划分之外配出 7 对果色，少于冻结要求的 24 对。新取 CGN 生菜和亚麻的 4,300 条可解码种子观测，2,827 个编号、37 个试验。未使用后年颜色选对。新面板 48 个编号、19 个后年试验、两个新句式，23 对生菜、1 对亚麻。所选 48 个后年颜色均与其早年相同；全体可比较的 1,447 条后年观测仍有 3 条变化。有明确来源细胞、试验、编号和年份可追溯。','']
    if 'behavior' in d:
        lines.append('独立种子行为。'+ '；'.join(f"问法 {int(f)+1} 中，八次全部按编号选择的有 {v['all8']}/24 对，真表和错配相对后年真值分别为 {v['later_hits']['linked']}/96、{v['later_hits']['swapped']}/96，真表对最强基线提高 {100*v['gain']:.2f} 个百分点" for f,v in d['behavior']['frames'].items())+'。')
    lines+=['','|材料／问法|自然减正确行|自然增竞争行|自然完整交换|扣等幅旋转后的竞争优势|有效对|交换改首词|','|---|---:|---:|---:|---:|---:|---:|']
    for panel in ('old','fresh'):
        for f,x in d.get(panel,{}).items():
            a=x['arms'];val=x['contrasts']['same_rival_dominance']['mean']
            lines.append(f"|{'旧果色' if panel=='old' else '新种子'} {int(f)+1}|{a['own']['drop']:.3f}|{a['rival']['drop']:.3f}|{a['full']['drop']:.3f}|"+('无' if val is None else f'{val:.3f}')+f"|{x['dose']['eligible']}/24|{a['full']['flips']}/96|")
    lines+=['','旧果色上两个来源的作用达到了加入非加性校正的冻结门。新面板首次前向前保存按旧面板学得的有符号常数 −1.675 logit。']
    for f,v in d.get('fresh',{}).items():
        corr=v['contrasts']['fixed_interaction_gain'];lines.append(f"新问法 {int(f)+1} 的常数校正对联合自然写入的平均绝对误差改善 {corr['mean']:.3f} logit，迁移门{'通过' if corr['passed'] else '未过'}。竞争行相对正确行优势的双层聚类门{'通过' if v['dominance'] else '未过'}。")
    for f,z in d.get('B39',{}).items():
        pieces=[]
        for key,label in [('GU','八单元原生乘积'),('bypass','末层注意力后残差'),('remaining','末层其他单元')]:
            c=z[key]['matched'];value=c['mean'];pieces.append(label+('无' if value is None else f" {value:+.3f} logit")+f"（{c['eligible']}/24 对，{'通过' if z[key]['passed'] else '未过'}）")
        lines.append(f"新问法 {int(f)+1} 相对等幅旋转的恢复效应为 "+'、'.join(pieces)+'。')
    for key in ('missing_fresh','missing_B39'):
        if key in d:lines.append('未进入后续步骤的原因 '+d[key])
    lines+=['','部分原题分差很大，交换查询仍保留同一首词。旧 192 题中 8 次换首词全部在同一问法。CGN20798 只换表的行序，在同一问法的一种行序中交换查询使 red 变 orange，另一行序仍为 red。新种子 192 道全部保持首词，正确行的自然分量单独改动使原色分差平均上升 0.977、1.457；竞争行则使其下降 4.469、5.406。反例包括实物往年色与后年观测改变，以及错配资料使模型准确读取错误的对应关系。B39 八单元为 6914、5605、4242、9707、3569、8578、17371、16400，G 与 U 的乘积写出和已有残差可有交互。单列恢复的效果无法直接相加成百分比。组效果也无法分摊到每个单元。','',
    '外部覆盖仍为 119,522 个有花色的标准化物种名。真实照片 39 个常见绿灰物类有无资料命名的末层组干预证据。两行档案的局部选源证据不承担几十万种物品的逐种知识定位。下一阶段须分辨色词专用与跨属性检索；而无资料的物种知识路线要先通过同属不同色和名字变体的独立行为门。','',
    f"技术归档 {ack['run']} 共 {ack['items']} 件、{ack['bytes']:,} 字节，每件按正式对象读回核对 SHA-256。回执 {ack['receipt']}，缺件 {len(ack['missing'])}，证据状态 {ack['evidence']}。逐 token 复算的最大概率绝对误差 {qa['max_errors']['softmax']:.3g}，VO 残差投影误差 {qa['max_errors']['VO']:.3g}。运行入口为 tests/gpt5/fruit_query_components.py freeze 和 run_routine_test.py 经协议 collect；复核入口为 fruit_competition_review.py、test_fruit_query_replay.cjs 和 finish_query_components.py。统一对象查询与离线 3D 可回查原题、token、通道、剂量及缺测原因。清理仅移除本轮经核实的空目录。",'',
    '[系统总结](../../../tests/gpt5/result/fruit_query_components_v1/物品颜色与来源电路-系统总结.md) · [逐题三维回放](../../../tests/gpt5/result/routine-work/'+w.name+'/query-components-3d.html) · [正式读回](../../../tests/gpt5/result/fruit_query_components_v1/closeout.json)']
    search=read(OUT/'search-readback.json');assert search['id']==ack['run'] and search['count']==1
    lines+=['','按冻结方法在正式中心检索返回本次运行一条，详情 reason 保存了本轮新增验证内容。当前协议对 new_acquisition 的相似提示摘要不填 new_validation，需要打开记录详情查看。']
    block='\n\n'+'\n'.join(lines)+'\n'
    append_record(block)
    print('Logged Phase 3146 in the GPT5 research memo',mark)

if __name__=='__main__':main()
