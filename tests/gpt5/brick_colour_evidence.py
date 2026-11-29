"""Read exact design headers and cross-check two encodings of public manufacturer cards."""
import json
import re
import shutil
from html import unescape
from pathlib import Path
from urllib.request import Request, urlopen

from brick_colour_sources import ABO,CASES,D,ROOT,checked_dir,file_sha,read,save,write_lines
from brick_colour_manufacturer import SHOP
from fresh_identity_view import PAGE,render

def normal(label):
    return ''.join(c for c in label.casefold() if c.isalnum())

def shop_source():
    folder=D/'source-cache'
    path=folder/'shop-local.html'
    if not path.is_file():
        with urlopen(Request(SHOP,headers={'User-Agent':'AI2050 catalogue research'}),timeout=18) as r:
            raw=r.read(4*2**20+1)
        if len(raw)>4*2**20:raise ValueError('Manufacturer sample larger than budget')
        path.write_bytes(raw)
    return path

def variants(html):
    visible={}
    for card in re.findall(r'<li\b[^>]*>(.*?)</li>',html,re.S):
        element=re.search(r'alt="Element (\d+)"',card)
        design=re.search(r'data-test="pab-item-elementId"[^>]*>ID: (\d+)',card)
        if not element or not design or design[1] not in CASES:continue
        fields={'element':element[1],'design':design[1],
                'label':unescape(re.search(r'data-test="pab-item-title"[^>]*>([^<]+)',card)[1]),
                'colour':unescape(re.search(r'aria-label="Color: ([^"]+)',card)[1]),
                'quantity':int(re.search(r'data-test="pab-quantity-in-set"[^>]*>Qty in set: (\d+)',card)[1])}
        assert element[1] not in visible
        visible[element[1]]=fields
    payload=json.loads(re.search(r'<script\b[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>',html,re.S)[1])
    hydrated={}
    def traverse(v):
        if isinstance(v,list):
            for child in v:traverse(child)
        if not isinstance(v,dict):return
        if v.get('__typename')=='SearchResultElement' and v.get('designId') in CASES and 'facets' in v:
            record=dict(element=v['id'],design=v['designId'],label=v['name'],
                        colour=v['facets']['color']['name'],quantity=v['quantityInSet({"sku":"71840"})'])
            if record['element'] in hydrated:assert hydrated[record['element']]==record
            hydrated[record['element']]=record
        for child in v.values():traverse(child)
    traverse(payload)
    assert hydrated==visible and visible
    return [visible[k] for k in sorted(visible)]

def measure():
    checked_dir(D,64*2**20,operation='恢复目录逐项证据和生成回放')
    plan=read(D/'protocol.json')
    assert plan['analysis']['selection']['sentinels']==CASES and file_sha(D/'test.py')==plan['entrypoint_sha256']
    snap=read(D/'source-snapshot.json')
    bykey={r['key']:r for r in snap}
    assert all(bykey[k].get('status')==403 for k in ['rb-3001','publisher-download-rights'])
    source=shop_source()
    rows=variants(source.read_text('utf8'))
    manual=read(D/'manufacturer.json')
    assert all(item in rows for item in manual['variants'])
    save(D/'manufacturer-cards.json',dict(cards=rows,source=SHOP,set='71840',
         sha256=file_sha(source),verification='HTML visible product cards and separately parsed embedded typed records matched exactly on five fields. Same publication.'))
    cases=[];items=[];head_files={}
    for i,design in enumerate(CASES):
        src=bykey['ld-'+design.replace('/','_')]
        path=D/'source-cache'/src['file']
        assert src['sha256']==file_sha(path)
        lines=path.read_text('utf8').splitlines()
        def field(prefix):
            values=[line.removeprefix(prefix) for line in lines if line.startswith(prefix)]
            assert len(values)==1
            return values[0]
        name=field('0 Name: ').replace('\\','/')
        assert name==design+'.dat'
        label=lines[0].removeprefix('0 ');author=field('0 Author: ');lic=field('0 !LICENSE ')
        assert 'CC BY 4.0' in lic
        kind=field('0 !LDRAW_ORG ')
        category=('子部件' if kind.startswith('Subpart ') else '改号转向文件' if label.startswith('~Moved to ') else
                  '带图案部件' if design=='3001p17' else '普通部件')
        matches=[r for r in rows if r['design']==design]
        equal=bool(matches and all(normal(r['label'])==normal(label) for r in matches))
        alias_reason='同号说明仅为大小写或空格差异' if equal else '两目录精确映射及独立第二名称无'
        reason=dict(子部件='几何子部件，独立商品颜色无',改号转向文件='文件转向 3023b，未认证模具一致',
                    带图案部件='名称含 white，描述的是印花部位，底色无',普通部件=alias_reason)[category]
        head=dict(filename=name,description=label,author=author,licence=lic,kind=kind,url=src['url'],sha256=src['sha256'])
        copied='ldraw-'+design.replace('/','_')+'.dat'
        shutil.copyfile(path,D/copied);head_files[copied]=src['sha256']
        case=dict(case_id=design,ldraw=head,status=category,manufacturer_same_number=matches,
            normalized_labels_equal=equal,explicit_crosswalk=None,independent_second_name=None,
            rebrickable_fields=None,exclusion=reason,model=None,model_reason='材料未过门，未运行 Qwen')
        cases.append(case)
        points=[[j+1,i+1,r['quantity'],f"{r['element']} · {r['colour']} · 套装内 {r['quantity']} 件"] for j,r in enumerate(matches)]
        items.append(dict(id=design,name=design+' · '+' '.join(label.split()),aliases=[name,label]+[r['element'] for r in matches],
            points=points,source=case,text=f'{category}。{reason}。同号商品卡 {len(matches)} 条。模型原值无 · 材料未过门。'))
    write_lines(D/'case_results.jsonl',cases)
    eq=[r['case_id'] for r in cases if r['normalized_labels_equal']]
    abo=read(ABO/'analysis/conclusion.json')
    summary=dict(run=read(D/'registration.json')['id'],sentinels=len(cases),matching_design_numbers=len(set(r['design'] for r in rows)),
        element_cards=len(rows),same_normalized_names=eq,licensed_headers=len(head_files),
        confirmed_alias_designs=0,eligible_family_total=None,model_forward=False,
        material_passed=False,abocomparison=dict(ids=abo['ids'],color=abo['listed_colour_ids'],strict=abo['eligible'],bound=abo['hindsight_category_bound']))
    save(D/'conclusion.json',summary)
    save(D/'validation.json',dict(licensed_files=head_files,shop_sha256=file_sha(source),two_encodings_agree=len(rows),
        manufacturer_witness_matches=len(manual['variants']),exact_ldraw_ids=len(cases),cross_catalogue_identity_verified=None,
        limits='LDraw name verified against exact header. Catalogue source bodies for Rebrickable unavailable. Six card positions are a single loaded page, not a count of inventory, prevalence, or physical specimens.'))
    render(D,items,'制品设计、元素与目录配色',['同号元素序号','样件序号','套装 71840 内件数'])
    page=(D/PAGE).read_text('utf8')
    page=page.replace('逐照片原始观察','逐项目录原值').replace('没有较有把握的肯定色标','本页无同号商品卡')
    page=page.replace("colors:r.color_codes,signed_confidence:'正值为肯定，负值为否定；绝对值为原把握度编码。0 表示无该属性字段。',observations:r.source","record:r.source")
    page=page.replace('cmax:r.source?4:10','cmax:'+str(max(r['quantity'] for r in rows)))
    (D/PAGE).write_text(page,'utf8')
    (D/'研究结果.md').write_text(report(summary,rows,bykey),encoding='utf8')
    with (D/'output.log').open('a',encoding='utf8') as log:
        print(f'Completed {len(cases)}/{len(cases)} design records and {len(rows)} manufacturer card checks. No model forward.',file=log,flush=True)
    print(summary)

def report(s,rows,bykey):
    return f"""# 同一个积木名字能确定什么颜色？

本轮先查正式中心，精确方法、Rebrickable 和 LDraw 各命中 0 条，ABO 命中 32 条，Flickr30K 命中 1 条。核验了既有商品材料和同框双名运行的回执与指定文件哈希。ABO 原档有 {s['abocomparison']['ids']:,} 个商品 ID，{s['abocomparison']['color']:,} 个有美区英文颜色字段。原有结论表明同商品大类有多种配色。本轮把问题细化到同一制造商设计号、相同商品名及同一个实际套装。

事前指定 9 个零件或子件编号。每个均取得 LDraw 正式文件，逐件核对内部文件名、作者、库类型、更新批次、CC BY 4.0 声明及原字节哈希。研究再用制造商的公开套装目录补充可复核反例，作为探索性参照；该单页没有抽样代表性。以作品署名的原始零件文件随档保存，保留原作者和许可。制造商只归档少量事实与来源指针。[LDraw 文件头标准](https://ldraw.org/article/398.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [制造商目录]({SHOP})

|同一套装的设计号|颜色元素号|目录色|件数|
|---|---|---|---:|
"""+'\n'.join(f"|{r['design']}|{r['element']}|{r['colour']}|{r['quantity']}|" for r in rows)+f"""

这页实测 {len(rows)} 条元素记录，涉及 {s['matching_design_numbers']} 个样件同号设计。独立解析可见商品卡及页面内的结构化字段，逐条核对设计、元素、名称、颜色和件数。设计 3001 的两个元素叫同一个名字，套装 71840 中各 1 件，300121 为亮红、300123 为亮蓝。对这两个元素均匀取样，任何只输入该设计名、对两条给出同一单色的规则，至多命中 1/2。该条件性上限不估计市场颜色频率。官方教育清单在第 1 页也将元素 300121 列为红色；两份出版物来自同一制造商。[教育零件表]({read(D/'manufacturer.json')['education']['url']})

九件中 6 个是普通部件，另各有一个印花件、转向文件和子件。LDraw 的 3001p17 在品名中标出白色十字；它说明印花，不能填作底色。s/3001s02 是几何子件。3023 在该版 LDraw 中明确转向 3023b，制造商仍在所取页面写 3023。将不同模具或印花按数字前缀合并会污染结果。{len(s['same_normalized_names'])} 个同号设计的两处英文名去掉大小写和空格差异后完全相同，无法作为独立措辞的实验对照。[3001 原档](https://library.ldraw.org/library/official/parts/3001.dat) · [3023 转向原档](https://library.ldraw.org/library/official/parts/3023.dat)

Rebrickable 官方下载说明页和 3001 单件页在本次直读均返回 HTTP 403。其官方 API 说明推荐目录导出，并注明 API 需要个人密钥。当前导出许可、版本、映射表以及英文名的编写来源没有由本次直接记录确认，未调用认证接口或下载库存。这九件有 0 件取得全部双名条件，全库符合条件的家族数为未知。没有运行 Qwen，模型激活、干预剂量和恢复结果均缺测。9 个定向样件不能检验需要 34 个独立家族的行为命题。[Rebrickable 发布者说明](https://rebrickable.com/api/)

对语言机制的约束在于，同一个输入名可同时对应真的红色元素和真的蓝色元素。研究“模型是否知道颜色”时必须先指定要预测的是实物变体，还是设计的颜色分布。项目已证实的旧 B39 绿灰组干预范围不变，RDC 和图谱没有新增神经因果边。下一轮优先核查有实物色与可分辨真实别名的独立资料，或以本轮同名多色设计作负对照；重复下载同一目录无法解决身份不可辨识。可先小查英国 National Fruit Collection 逐登录号、名称出处与果肉或果皮**一项**实测颜色，和既有 CGN/ABO/花色工作查重。单一苹果物种或同一栽培系不能充作大量独立上位家族，另查可直接支持跨材料身份的出处与使用范围。[收藏卡候选](https://www.nationalfruitcollection.org.uk/full2.php?fruit=apple&id=1204)

[逐件目录值及缺测原因 3D]({PAGE}) · [同号制造商记录与零件文件索引](case_results.jsonl)
"""
