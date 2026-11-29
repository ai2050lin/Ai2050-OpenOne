"""Check the external material panel, publish via the centre protocol, and index once."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from club_shirt_material import OUT, TITLE, WHY, read, get_rows
from fresh_identity_view import PAGE
from close_sibling_capacity import common_roles, publish, finish
from build_object_colour_index import lookup


def report():
    c=read(OUT/'conclusion.json')
    rows=get_rows('case_results.jsonl')
    assert len(rows)==98 and c['confirmed_pairs']==2
    table=['|赛区|身份|两名写法不同|已读当季官方球衣或套装栏|独立实物资料齐备的俱乐部|可配对|','|---|---:|---:|---:|---:|---:|']
    for l,name in [('en','英格兰'),('de','德国'),('es','西班牙'),('it','意大利'),('fr','法国')]:
        s=c['leagues'][l]
        table.append(f"|{name}|{s['clubs']}|{s['aliases']}|{s['primary']}|{s['eligible']}|{s['pairs']}|")
    texts=[
        '# '+TITLE,
        '2018/19 五个顶级联赛共 98 家男子俱乐部。两份赛程逐队核实了全部身份，其中 89 家的两种名称在去除大小写、重音和标点后仍有差异，含仅相差 FC 的称呼。四家满足两种中性称呼、当季明确主色、相邻季稳定、独立实物核对，组成两对。按原门需要 24 对，因此本轮完成材料调查，Qwen 行为、token 和神经元数据均缺测。其余 94 家各有缺件或歧义。',
        '## 这个材料要区分哪两种解释',
        '看到一个物名后答对颜色，可以是记住了这个物品，也可以是听到所属类别后猜了常见颜色。若只告诉俱乐部名称，同联赛同赛季的两件主场上衣有明确不同的躯干主色，同一个联赛答案至多答中一端。换成真实简称后还能分别答对，才值得跟踪身份信息流向哪一层。外部球衣证据只供研究者评分。已发表的赛季、物品和数据源按公开发现材料登记。',
        '中心按俱乐部、主场上衣、英文同义词和相近问题查重，复用赛事领骑衫和双名称档案。新增验证量为俱乐部身份、赛季和常规主场款式能否共同给出独立可区分的物对。运行先冻结五联赛全部俱乐部的范围、身份判据、颜色来源及配对规则，再检查颜色。每个身份须在两个名录的精确日期、主客位置、得失球相同的场次至少 12，并超过两个方向的次优候选四倍，全部一一对应。名称不同包括表面缩写，仍需以后自由回答才能判断模型是否认同两个叫法。',
        '\n'.join(table),
        '英超联赛出版方三季手册各提取 20 家，仅取主场上衣栏，并视觉核过版面。2018/19 年的 20 个栏位另从可检索的同版 PDF 逐项对读，20/20 一致。镜像与原版属于同一份证据。意甲 20 家核的是联赛第一套登记表；目前只有按页索引的转录，原 PDF 文件未能直接取回。德、西、法另各核到一家俱乐部的当季一手描述，其余队的季刊、链接或样衣目录还不能证明上衣躯干颜色。逐题留下哪项尚缺。[英超官方赛季手册](https://premierleague-static-files.s3.amazonaws.com/premierleague/document/2018/09/19/ef4c62c9-6b19-4189-a064-d212cbf68ce7/PL_Handbook_2018-19_Digital.pdf) · [意甲第一套登记表，第 1 页](https://img.legaseriea.it/vimages/16fdc2fa3a171380/all._circolare_confondibilit___colori_divise.pdf)',
        '## 两对真实物品与三类反例',
        '利物浦红对曼城蓝，曼联红对热刺白。英超手册第 29、31、33、39 页分别记下这四件主场上衣。相邻季手册同向，另有实际销售单件的评级、尺码或单件状态与主色。曼城 S 号单件记有背面抽丝，躯干蓝、袖细节深蓝。热刺为带 Kane 10 印号的 2XL 白色主场款。两对没有复用俱乐部，共用一份联赛官方目录，两个红色单件也来自同一档案商户。相邻季及其他语言版本不增加独立家族数。[利物浦实物记录](https://classic11.com/products/2018-19-liverpool-home-football-shirt-xl) · [曼城实物记录](https://thevault.co.uk/products/2018-19-manchester-city-home-shirt-excellent-s) · [曼联实物记录](https://classic11.com/products/2018-19-man-utd-home-football-shirt-l) · [热刺实物记录](https://thesoccerarchive.com/collections/premier-league/products/tottenham-2018-19-vaporknit-home-shirt-kane-10-2xl)',
        '纽卡斯尔的手册与单件均为黑白条纹，未取单一主色。帕尔马联赛登记第一栏为黑，独立刊物把十字款归为常规主场，保留款式冲突。埃弗顿一件蓝色单品还标有 Football Aid，另一正常主场单件有品相但本轮未核定该件颜色。比利亚雷亚尔厂商发布与转载同源，南特两个相邻赛季的同一俱乐部资料支持黄色稳定，仍欠独立实物。皇马的单件记录为香草色，媒体文字白色，双名也未补齐。资料可以与首次印象一致，仍需核到可重看的物品。[帕尔马赛季款式](https://www.passionemaglie.it/maglie-serie-a-2018-2019/) · [南特相邻季主场上衣](https://www.fcnantes.com/articles/article2809.php?num=18891)',
        '同一联赛已有 n 家合格俱乐部，单色最大组 m 家，则最大互不重叠异色对数为 min(⌊n/2⌋,n−m)。每个物对用两家，其中至少一家来自最大组以外。每轮配剩余数量最多的两个异色组可以达到这个上限。逐对另核了联赛、不同颜色、俱乐部唯一以及两种来源。固定两套商品目录和本轮已用的名称、年份匹配写法，分别在五个赛区找到 10、4、4、6、3 家当季候选。仅这 27 家即使全部取到独立文件，按联赛人数也最多 13 对。漏掉 Man Utd 等商家写法以及目录外手藏品是已知限制。全体 98 家只按同联赛和不同身份计算的宽松上界为 49 对，实际完整证据容量未定。',
        '下一轮先复用 98 条身份、60 个英超栏位和两对已证实配对，按缺件补同一赛季和款式可追溯的独立比赛照片、馆藏或实穿球衣。优先补德、西、法的官方及独立两端与意甲的独立实物，不重跑赛程交叉识别。按新增来源报告新增物对，保留原有冲突并冻结正式名和简称的独立家族分配。达到 24 对才做无色提示自由回答，并对照只给联赛和使用同一俱乐部中性简称的结果。此材料调查没有产生新的颜色头、MLP 单元或长期参数记忆证据。',
        '[98 家逐项缺件、来源及 3D](物品原值-3D.html) · [逐项材料与拟用题面](case_results.jsonl)'
    ]
    (OUT/'研究结果.md').write_text('\n\n'.join(texts)+'\n','utf8')


if __name__=='__main__':
    if sys.argv[1]=='report':
        report()
    elif sys.argv[1]=='archive':
        assert read(OUT/'browser.json')['n']==98 and not read(OUT/'browser.json')['errors']
        roles=common_roles()
        for n in ('frame.json','fixture-sources.json','kit-sources.json','handbook-fields.json','en18-field.json',
                  'extra-kit-facts.json','specimen-index.json','specimens.json','collection-index.json',
                  'collection-specimens.json','pairs.json'):
            roles[n]='evidence'
        publish(OUT,WHY,roles,['club_home_colour_history.py','club_shirt_material.py','club_shirt_sources.py',
               'club_shirt_specimens.py','club_shirt_collection.py','club_shirt_evaluate.py','fresh_identity_view.py',
               'fresh_identity_view.html','test_fresh_identity.cjs','build_object_colour_index.py'],sys.argv[2])
    elif sys.argv[1]=='memo':
        for name,cid in [('Man City','en/Manchester City'),('Everton','en/Everton FC')]:
            buf=StringIO()
            with redirect_stdout(buf):
                lookup(name)
            matches=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
            assert len(matches)==1 and matches[0]['case']==cid and matches[0]['model_measured'] is False
            assert Path(matches[0]['replay'].split('#')[0]).is_file()
        finish(OUT,OUT,3242,TITLE,PAGE)
        print('Archived confirmed and missing cases searchable by alias; appended GPT5 MEMO.')
