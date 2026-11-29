"""Produce the incremental evidence ledger, source-level playback and disjoint pairing audit."""
from collections import Counter,defaultdict
from functools import lru_cache
from urllib.parse import urlparse

from club_shirt_independent import ROOT,OUT,PARENT,get_rows,write_rows,read,save,digest,file_sha,TITLE
from club_shirt_facts import FACTS
from club_shirt_evaluate import match_pairs
from fresh_identity_view import render,PAGE

CHANNELS=['identity','current','adjacent','specimen']
LABELS={'identity':'中性双名','current':'常规主场躯干','adjacent':'邻季同色','specimen':'独立当季实物','open':'缺件','ambiguous':'多色','exception':'反例'}
SECTIONS={'en':'英格兰','de':'德国','es':'西班牙','it':'意大利','fr':'法国'}


def registry():
    urls=read(OUT/'sources.json')
    http=read(OUT/'source-hashes.json')
    imgs=read(OUT/'image-hashes.json')
    books=read(OUT/'handbook-images.json')
    urls.update(book18=books['en18_publisher']['url'],book19=books['en19']['url'],
        ars_old='https://classic11.com/products/2018-19-arsenal-home-football-shirt-l',
        it18=read(PARENT/'kit-sources.json')['it18']['url'],
        nantes18='https://www.fcnantes.com/articles/article2809.php?num=24259',
        psg_official='https://twitter.com/PSG_inside/status/994910388507508736',
        bayern_coman='https://thesoccerarchive.com/products/bayern-munich-2018-19-home-shirt-coman-29-m')
    urls.update({k:v['url'] for k,v in imgs.items() if k not in urls})
    sources={k:dict(page=url,page_bytes=http.get(k),image=imgs.get(k)) for k,url in urls.items()}
    for k,other in [('book18','en18_publisher'),('book19','en19')]:
        sources[k]['page_bytes']=books[other]
    # Keys may refer to a page, an image linked by that page, or both.
    save(OUT/'source-register.json',sources)
    return sources


def exact_count(hues):
    @lru_cache(None)
    def best(seq):
        if len(seq)<2:return 0
        return max([best(seq[1:])]+[1+best(seq[1:i]+seq[i+1:]) for i in range(1,len(seq)) if seq[i]!=seq[0]])
    return best(tuple(sorted(hues)))


def inherited_channels(row):
    hue=row['hue']
    channels=dict(identity=row['distinct'] and 'bordeaux' not in row['case_id'].lower())
    channels['current']=hue if any(e['kind'] in ('primary','registered_first') for e in row['evidence']) else None
    channels['adjacent']=hue if hue and any(e['kind']=='adjacent' and e['hue']==hue for e in row['evidence']) else None
    # Additional primary verification is required for adjacent-season evidence on new admissions.
    if row['league']=='it':channels['adjacent']=None
    channels['specimen']=hue if hue and any(e['kind']=='specimen' and e['hue']==hue for e in row['evidence']) else None
    return channels


def run():
    frame=read(OUT/'frame.json')
    assert all(file_sha(PARENT/n)==s for n,s in frame['parent_files'].items())
    base=get_rows(PARENT,'case_results.jsonl')
    src=registry()
    grouped=defaultdict(list)
    for club,channel,hue,refs,note in FACTS:
        assert club in frame['included'] and all(k in src for k in refs) and channel in LABELS
        grouped[club].append(dict(channel=channel,colour=hue,sources=refs,detail=note))
    assert set(grouped)==set(frame['included'])
    rows=[]
    for p in base:
        cid=p['case_id'];obs=grouped.get(cid,[])
        before=inherited_channels(p);after=dict(before)
        for e in obs:
            ch=e['channel']
            if ch in CHANNELS:after[ch]=True if ch=='identity' else e['colour']
        qualified=bool(after['identity'] and after['current'] and after['current']==after['adjacent']==after['specimen'])
        if not obs:assert qualified==p['eligible'],cid
        missing=[LABELS[ch] for ch,v in after.items() if not v]
        if after['current'] and any(after[k] and after[k]!=after['current'] for k in ('adjacent','specimen')):
            missing.append('来源间主色冲突')
        if not obs and not qualified:missing=list(p['missing'])
        alias=('U.C. Sampdoria' if cid=='it/Sampdoria' else p['alias'])
        rows.append(dict(case_id=cid,league=p['league'],noun=p['noun'],alias=alias,prior_alias=p['alias'],selected=bool(obs),
            prior_eligible=p['eligible'],eligible=qualified,hue=after['current'],question=p['question'],prior_channels=before,
            channels=after,changed=[k for k in CHANNELS if before[k]!=after[k]],missing=missing,observations=obs,
            parent_evidence=p['evidence'],prior_missing=p['missing'],model_measured=False,native=None,model_answer=None))
    write_rows('case_results.jsonl',rows)
    assert not any(r['prior_eligible'] and not r['eligible'] for r in rows)
    by={r['case_id']:r for r in rows}
    parent_pairs=read(PARENT/'pairs.json')
    pairs={};stats={}
    for league in SECTIONS:
        part=[r for r in rows if r['league']==league]
        verified=[r for r in part if r['eligible']]
        old=parent_pairs[league]
        prior_ids={cid for pair in old for cid in pair}
        additional=match_pairs([r for r in verified if r['case_id'] not in prior_ids])
        keep=old+additional
        optimal=exact_count([r['hue'] for r in verified])
        pairs[league]=keep if len(keep)==optimal else match_pairs(verified)
        assert len(pairs[league])==optimal
        used=[x for pair in pairs[league] for x in pair]
        assert len(set(used))==len(used)
        for a,b in pairs[league]:
            assert by[a]['eligible'] and by[b]['eligible'] and by[a]['hue']!=by[b]['hue']
        stats[league]=dict(n=len(part),selected=sum(r['selected'] for r in part),old=sum(r['prior_eligible'] for r in part),
            new=sum(r['eligible'] and not r['prior_eligible'] for r in part),eligible=len(verified),
            old_pairs=len(old),pairs=optimal,ceiling=(len(prior_ids)+sum(r['selected'] for r in part))//2)
    total=sum(a['pairs'] for a in stats.values())
    c=dict(leagues=stats,new_clubs=[r['case_id'] for r in rows if r['eligible'] and not r['prior_eligible']],
           selected=len(grouped),official_gate=24,material_gate=total>=24,previous_pairs=sum(map(len,parent_pairs.values())),
           pairs=total,delta_pairs=total-sum(map(len,parent_pairs.values())),scoped_ceiling=sum(v['ceiling'] for v in stats.values()),
           full_frame_relaxed_upper=49,model_runs=0,changes={ch:sum(ch in r['changed'] for r in rows) for ch in CHANNELS},
           unresolved_selected=[r['case_id'] for r in rows if r['selected'] and not r['eligible']])
    save(OUT/'pairs.json',pairs);save(OUT/'conclusion.json',c)
    save(OUT/'validation.json',dict(exhaustive_pair_optima={k:v['pairs'] for k,v in stats.items()},parent_bytes_verified=frame['parent_files'],
           source_facts=len(FACTS),selected=len(grouped),cases=len(rows),model_values_present=0,
           distinct_case_ids=len(by),case_digest=file_sha(OUT/'case_results.jsonl'),pairs_digest=file_sha(OUT/'pairs.json')))
    assert len(by)==98 and all(r['model_measured'] is False and r['native'] is None for r in rows)
    exhibits(rows,src)
    report(c,rows)
    print('audited',len(grouped),'of',len(rows),'new verified clubs',c['new_clubs'],'pairs',c['previous_pairs'],'->',total,
          'channel changes',c['changes'],'batch ceiling',c['scoped_ceiling'],'model runs 0',flush=True)


def exhibits(rows,sources):
    cases=[]
    for r in sorted(rows,key=lambda r:(not r['selected'],not r['eligible'],r['case_id'])):
        points=[];details=[]
        for j,e in enumerate(r['observations']):
            hrefs=[sources[k]['page'] for k in e['sources']]
            text=LABELS[e['channel']]+' · '+e['detail']
            points.append([j+1,list(LABELS).index(e['channel']),len(e['sources']),text])
            details.append(text+' '+' '.join(hrefs))
        # No surrogate measurement for clubs outside the incremental panel.
        if not points and r['eligible']:
            points.append([0,3,len(r['parent_evidence']),'上轮已核实，沿用父档'])
        summary='本轮已核' if r['selected'] else '沿用上轮，本轮未单独复查'
        cases.append(dict(id=r['case_id'],name=r['noun'],aliases=[r['noun'],r['alias']],points=points,empty_text='无',
            text=' · '.join([r['alias'],summary,r['question'],'材料齐备' if r['eligible'] else '待补 '+'、'.join(r['missing']),
                             *details,'Qwen 原答、token、部件和神经元原值无；实物材料尚未达到 24 对。'])))
    render(OUT,cases,TITLE,['逐队核验条目序号','证据项类型编号','此条目引用数（不等于独立来源数）'])
    save(OUT/'lookup.json',[r|dict(measured=False) for r in read(OUT/'lookup.json')])


def report(c,rows):
    lines=['# '+TITLE,
        f"同季同联赛、不复用俱乐部的异色对从 {c['previous_pairs']} 增到 {c['pairs']}，净增 {c['delta_pairs']} 对。98 家原名册中事前选定 {c['selected']} 家，对这些球队补官方赛季、躯干部位、独立藏品或身份称呼；{len(c['new_clubs'])} 家新增合格，{len(c['unresolved_selected'])} 家保留具体缺口，另 83 家沿用上轮。24 对材料门未达，本轮 Qwen 前向、自由回答和原生干预均为零。",
        '## 如何核定一件上衣',
        '先向中心查询俱乐部、实穿、馆藏、比赛日、主场上衣及相应球队名，核对父档回执。沿用 2018/19 五个联赛、两份赛程查实的 98 个身份和上轮两对。新一批含意甲第一栏有单一基本色的所有球队、德国西班牙法国各一支已有一手来源的球队及各自卫冕冠军，另含档案已指出具体缺件的阿森纳和埃弗顿。按这个取样范围登记后才查新来源。正式名称即使与简称只差 FC，也不增加俱乐部数量。',
        '对每家分别核中性双名、当季联赛普通主场上衣的躯干、相邻季同色、当季独立实物。前两季的俱乐部发布可能共用同一来源，独立藏家还需要可辨的日期、款式、物品与部位。商售原件、球员配发、实际穿着、特殊场次按出处分别标注。某场由哪家主场作赛不能决定球员穿什么。版权图像只在本机核读，档案保留公开链接、原字节可得时的 SHA、可复核的部位记录及获取失败；无授权素材不打包。',
        '|赛区|本轮复查|新增合格俱乐部|累计合格俱乐部|之前→现在的配对|','|---|---:|---:|---:|---:|']
    for k,s in c['leagues'].items():
        lines.append(f"|{SECTIONS[k]}|{s['selected']}|{s['new']}|{s['eligible']}|{s['old_pairs']} → {s['pairs']}|")
    lines+=['','本轮新增齐备的对象为 '+'、'.join(c['new_clubs'])+'。尚未解决的入选对象为 '+'、'.join(c['unresolved_selected'])+'。每家均可查到实物证据与仍缺的条件。',
        '意大利新增一对是罗马红与桑普多利亚蓝。罗马为 Džeko 9 号签名主场单件，次季俱乐部写明红身黄饰。桑普多利亚的 Quagliarella 当季原件为蓝底、胸前彩带及十字盾。俱乐部在 2017 年 5 月 27 日明确宣布次日迎战那不勒斯将提前穿 2017/18 新主场款；次日官方比赛照片同时拍到两队，左侧有桑普盾徽和彩带可核。只看照片日期会把衣服错记到 2016/17。正式自称 U.C. Sampdoria 与赛程的简写归到同一俱乐部。[罗马签名实物](https://www.charitystars.com/product/dzeko-authentic-as-roma-signed-shirt-2018-19-1) · [桑普俱乐部赛前指定款式](https://www.sampdoria.it/news/2017/05/27/sampdoria-napoli-blucerchiati-campo-la-maglia-joma-201718/) · [同场官方赛报](https://www.sampdoria.it/en/news-en-2/team-en-2/2017/05/28/quagliarella-and-alvarez-soften-the-blow-as-napoli-run-out-winners/)',
        '英格兰新增一对是阿森纳红与埃弗顿蓝。两季英超手册的阿森纳栏文字都列红和白，正面图能区分红躯干、白袖及单列的裤袜。上轮阿森纳单件可直接复用。埃弗顿另找到了明确标有蓝色躯干、白色袖缘及常规主场身份的 L 号实物，与之前版本有疑问的 Football Aid 单件分开。[英超手册第 9 页](https://premierleague-static-files.s3.amazonaws.com/premierleague/document/2018/09/19/ef4c62c9-6b19-4189-a064-d212cbf68ce7/PL_Handbook_2018-19_Digital.pdf) · [埃弗顿独立单件](https://thevault.co.uk/products/2018-19-everton-home-shirt-excellent-l)',
        '南特是区分“球员真的穿过”和“衣服确实是当季常规款”的反例。对亚眠和客战第戎的正面符合当季黄身、绿色领袖、品牌和赞助标识。对尼姆的第 24 轮在主场却穿黑色纪念服。第 38 轮对斯特拉斯堡虽为黄色，藏家注明提前穿次季款，队徽与胸前图样也不同。几件衣服同属一个藏家，未把件数当独立观察者数。另有切沃蓝色客场拍品、佛罗伦萨只见局部队徽的图和拜仁原图访问超时，均保留原因。[南特俱乐部常规款](https://www.fcnantes.com/articles/article2809.php?num=24259) · [黑色纪念实物](https://www.maillots-nantes.com/maillot-fc-nantes-porte-par-anthony-limbombe-2018-2019/) · [提前换季实物](https://www.maillots-nantes.com/maillot-fc-nantes-porte-par-antonio-mance-2018-2019/)',
        f"数学上，同赛区 n 家可核俱乐部、最大单色组 m 家，最多 min(⌊n/2⌋,n−m) 对。逐队检查不复用，以独立穷举所有可配或跳过的组合核对最大值。在保留上轮两对的前提下也达到最大值。本批与旧合格俱乐部合在一起，哪怕待核者全部通过也最多 {c['scoped_ceiling']} 对。因此本轮能量化证据增量，无法单凭此批裁决全体是否可达到 24 对。全体只按赛区人数的宽松上界仍是 49。出处相同和某些队名仅为表面缩写会限制以后模型行为的解释。",
        '下一步应先找覆盖多个联赛、相同赛季、能逐件追溯的新增来源，与已有合格名单算一次同赛区可增加的容量上界。只有覆盖有望跨过 24 对或能裁决具体主要缺件时才继续。重复搜索同一商家同一藏品、换一种问法或更换阈值都不增加独立身份。本轮推进的是外部参照图谱，尚未测得任何球衣身份到色词的模型内部路径。',
        '[逐队外部证据 3D](物品原值-3D.html) · [同一原题、来源与缺件](case_results.jsonl)']
    (OUT/'研究结果.md').write_text('\n\n'.join(s if not s.startswith('|') else s for s in lines).replace('|\n\n|','|\n|')+'\n','utf8')

if __name__=='__main__':
    run()
