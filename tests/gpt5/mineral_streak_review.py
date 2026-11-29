"""Review source cells and locate the material gate at the level of distinct mineral groups."""
from collections import Counter
import json
from mineral_streak_reference import OUT,KEY,COLORS,read,save
from fresh_identity_view import render,PAGE

def build():
    src=read(OUT/'source.json');s=read(OUT/'conclusion.json')
    records=[json.loads(l) for l in (OUT/'case_results.jsonl').read_text('utf8').splitlines()]
    facts={v['case_id']:v for l in (OUT/'facts.jsonl').read_text('utf8').splitlines() for v in [json.loads(l)]}
    pairs=[json.loads(l) for l in (OUT/'pairs.jsonl').read_text('utf8').splitlines()];by={r['name']:r for r in records}
    items=[]
    for r in records:
        points=[];messages=[]
        for k,kind in enumerate(['surface','streak']):
            actual=set()
            for rid in r['refs']:
                f=facts[rid];assert f['names']==[r['name']]
                for c in f[kind]['colors']:
                    actual.add(c);points.append([f['table'],k,COLORS.index(c),f"{rid} · {kind} · {c} · "+('已解析' if f[kind]['parsed'] else '描述含未映射词')])
            assert actual==set(r[kind]['colors'])
            messages.append(('外观' if k==0 else '条痕')+' '+(r[kind]['single'] or (' / '.join(r[kind]['colors']) or '无')+'（缺单色参照）'))
        items.append(dict(id=r['name'],name=r['name'],aliases=[r['group'] or ''],points=points,text=' · '.join([*messages,r['group'] or '无结构组','；'.join(r['reasons']) or '已通过单体材料筛选','Qwen 原值无 · 仅外部参照'])))
    for p in pairs:
        a=by[p['a']];b=by[p['b']]
        assert not (a['reasons'] or b['reasons']) and a['surface']['single']==b['surface']['single'] and a['streak']['single']!=b['streak']['single'] and (a['group']==b['group'])==p['same_group']
    assert len(facts)==s['rows'] and len(pairs)==s['same_surface_pairs']
    render(OUT,items,'矿物外观色与粉末条痕',['原始表格序号','外观 0 ／ 条痕 1','基本色编号'])
    strict=sum(1 for p in pairs if p['same_group'])
    lines=['# 同样外观的矿物，能否通过粉末颜色区别？','',
        f"美国矿物学会公开鉴定表页面有 {src['tables']} 个 HTML 表格元素。只提取同时明确标有 Name、Color、Streak 的表格，取得 {s['rows']} 个数据行，其中 {len(s['ambiguous_rows'])} 行的矿物链接无法确定为唯一名称。其余行去重后为 {len(records)} 个单一名称。重复物种合并；分列保留外观与条痕的所有已识别基本色。含未识别修饰词或多个颜色时，严格单色栏记为缺测。这个表格子集的矿物和颜色分布不能外推到全部矿物。",'',
        f"{s['unambiguous_streak']} 个名字具有可解析的一种条痕色。外观和条痕均为可解析单一颜色的有 {s['strict_name_surface_and_streak']} 个。再核查 RRUFF/IMA 名称和结构组，排除旧题与带色名称后，有 {s['eligible']} 个。可找到 {len(pairs)} 对同外观、异条痕的不同矿物，其中 {strict} 对同结构组。多个配对可复用同一矿物。以下颜色是这份鉴定表在冻结映射下的记载；需要独立矿物学来源核对更细的色调。",'',
        '|配对名称|共同外观|前者／后者的条痕|结构组|','|---|---|---|---|']
    for p in pairs:
        a,b=by[p['a']],by[p['b']]
        lines.append(f"|{a['name']} / {b['name']}|{a['surface']['single']}|{a['streak']['single']} / {b['streak']['single']}|{a['group']} / {b['group']}|")
    lines+=['', '四个候选配对中如有重复实体，不可当作四个独立复制。鉴定表属于定性参考，缺每个标本的重复观察、反射谱和照明信息；矿物的结构组也可能提示条痕色。目前没有符合冻结条件的新原模型测试。之前两个矿物运行研究手标本外观色，本轮参照可以按名称回查粉末条痕，未改动旧实验的判定。','',
        '进一步验证应从已核对的矿物名录和独立鉴定资料扩大标本来源，预先区分观察外观还是粉末条痕、色调范围还是单一基本色。只有在同结构组内出现可区分身份的材料时，才有检验属类猜测的能力。USGS 原始反射光谱目录此轮返回 HTTP 403，未取得该库的测量值；反射光谱与粉末条痕属于不同参照。','',
        '[数值与字段位置 3D](物品原值-3D.html) · [美国矿物学会鉴定表]('+KEY+')']
    (OUT/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8');save(OUT/'validation.json',dict(source_fields_checked=len(facts),minerals=len(records),pairs=len(pairs),same_group=strict))

if __name__=='__main__':build()
