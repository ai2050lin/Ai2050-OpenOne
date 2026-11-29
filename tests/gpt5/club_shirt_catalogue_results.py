"""Compute three separate bounds, preserving non-enumerated cases and prior evidence."""
from collections import Counter
from datetime import datetime, timezone
from club_shirt_catalogue import OUT, LAST, TITLE, get_rows, rows, read, save, file_sha
from fresh_identity_view import render, PAGE

LEAGUES={'en':'英格兰','de':'德国','es':'西班牙','it':'意大利','fr':'法国'}
KNOWN='it/ACF Fiorentina'
BARCA='es/FC Barcelona'
LINK='https://www.oldfootballshirts.com/en/teams/f/fiorentina/old-fiorentina-football-shirt-s67503.html'

def bound(n,known):
    most=max(Counter(x for x in known if x).values(),default=0)
    return min(n//2,n-most)

def run():
    access=read(OUT/'access-policy.json')
    assert access['http']==200 and not any(access['allowed'].values())
    prior=get_rows(LAST,'case_results.jsonl')
    parent_sources=read(LAST/'source-register.json')
    trace=read(OUT/'frame.json')
    assert trace['prior_hashes']['case_results.jsonl']==file_sha(LAST/'case_results.jsonl')
    pairs=read(LAST/'pairs.json')
    cases=[]
    for p in prior:
        case=p['case_id']; chan=p['channels']
        excluded=case==BARCA and any('同宽' in o['detail'] for o in p['observations'])
        official=bool(chan['identity'] and chan['current'] and chan['current']==chan['adjacent'])
        canonical_urls=sorted({e['url'] for e in p['parent_evidence']}|{parent_sources[k]['page'] for e in p['observations'] for k in e['sources']})
        lead=case==KNOWN
        cases.append(dict(case_id=case,noun=p['noun'],alias=p['alias'],league=p['league'],question=p['question'],
            eligible=p['eligible'],channels=chan,missing=p['missing'],parent_urls=canonical_urls,
            non_specimen_complete=official,excluded_single_hue=excluded,
            exclusion='俱乐部当季官方介绍十道同宽红蓝条纹，前轮已审读该说明。' if excluded else None,
            catalogue_team=None,fully_inventoried=False,absence_established=False,source_count_unknown=True,
            catalogue_status='已曝光一条投稿，整季覆盖未知' if lead else '馆藏覆盖未知',
            item_leads=[dict(url=LINK,id='s67503',season='2018/19',role='home',contributor='Duncan',submitted='2019-02-18',
            separate_example=dict(contributor='retrofootballshirts',submitted='2021-02-21',variant='Edimilson Fernandes 单场袖章'),
            distinct_count=None,front_verified_this_run=False)] if lead else [],
            source_limit=access['url'],model_measured=False,model_answer=None,native=None))
    leagues={}
    for l in LEAGUES:
        group=[r for r in cases if r['league']==l]
        known=[r for r in group if r['eligible']]
        official=[r for r in group if r['non_specimen_complete']]
        possible=[r for r in group if not r['excluded_single_hue']]
        confirmed=bound(len(known),[r['channels']['current'] for r in known])
        assert len(pairs[l])==confirmed
        leagues[l]=dict(total=len(group),confirmed_clubs=len(known),pairs=confirmed,prerequisites=len(official),
            photos_only_ceiling=bound(len(official),[r['channels']['current'] for r in official]),
            possibly_eligible=len(possible),optimistic_ceiling=bound(len(possible),[r['channels']['current'] for r in possible]))
    total=lambda k:sum(v[k] for v in leagues.values())
    ids=[k for group in pairs.values() for pair in group for k in pair]
    by={r['case_id']:r for r in cases}
    for ll,ps in pairs.items():
        for a,b in ps:assert by[a]['eligible'] and by[b]['eligible'] and ll==by[a]['league']==by[b]['league'] and by[a]['channels']['current']!=by[b]['channels']['current']
    assert len(by)==98 and len(set(ids))==len(ids)==8
    assert total('prerequisites')==total('confirmed_clubs')==11 and total('photos_only_ceiling')==total('pairs')==4
    assert total('optimistic_ceiling')==48 and all(not r['absence_established'] for r in cases)
    rows(OUT/'case_results.jsonl',cases)
    save(OUT/'pairs.json',pairs)
    c=dict(study=TITLE,gate=24,leagues=leagues,lower=total('pairs'),source_only_ceiling=total('photos_only_ceiling'),
        global_ceiling=total('optimistic_ceiling'),additional_club_prereqs_at_least=48-total('prerequisites'),
        prior_verified=11,eligible_gain=0,prior_item_leads=1,fully_enumerated=0,unknown_catalogue_coverage=98,
        fully_checked_empty=0,fresh_photos=0,model_runs=0,scientific_status='external reference capacity, no model evidence')
    save(OUT/'conclusion.json',c)
    figs=[]
    for r in sorted(cases,key=lambda x:(x['case_id']!=KNOWN,not x['eligible'],x['case_id'])):
        pts=[]
        if r['eligible']:pts.append([1,1,1,'原档已核本队颜色 '+r['channels']['current']])
        if r['case_id']==KNOWN:pts.append([2,2,1,'s67503 · Duncan · 2019-02-18 · 家族内既有条目'])
        if r['excluded_single_hue']:pts.append([1,3,1,'官方当季红蓝等宽条纹 · 单一主色条件不合格'])
        txt=r['catalogue_status']+'。整季条目数未知。'+' '.join(r['missing'])+'。Qwen 原答、token、部件和神经元原值无。'
        if r['case_id']==KNOWN:txt+=' 已曝光原件 Duncan；另一例为单场袖章。'+LINK
        if r['exclusion']:txt+=r['exclusion']
        txt+=' 原题 '+r['question']+'  已有出处 '+' '.join(r['parent_urls'])
        figs.append(dict(id=r['case_id'],name=r['noun'],aliases=[r['noun'],r['alias']],points=pts,empty_text='无',text=txt))
    render(OUT,figs,TITLE,['来源阶段','证据类型','一条事实'])
    save(OUT/'lookup.json',[r|dict(measured=False) for r in read(OUT/'lookup.json')])
    save(OUT/'validation.json',dict(case_ids=len(by),distinct_pair_endpoints=len(set(ids)),no_unknown_labelled_absent=True,
        rule_checked=access['sha256'],verified_eligible_ids=sorted(r['case_id'] for r in cases if r['eligible']),
        same_set_as_official_ready=set(r['case_id'] for r in cases if r['eligible'])==set(r['case_id'] for r in cases if r['non_specimen_complete']),
        hashes={n:file_sha(OUT/n) for n in ['questions.jsonl','case_results.jsonl','pairs.json','conclusion.json']}))
    summary=['# 继续补球衣照片能否过 24 对材料门','',
        '沿用 2018/19 五联赛 98 家俱乐部和现有两轮原始出处。现有记录中，名称、当季主色和邻季同色三项均已核实的恰好是前轮已具独立实物的那 11 家。即使为每队都补到一张独立正面照片，只增加实物这一个证据项，仍只有 4 对。要凑足 24 个不共用球队的异色对，需要至少 48 家合格队，至少还有 37 家要补照片以外的证据。','',
        '|赛区|球队|三项均具备的球队|已核对数|只补独立实物的上界|允许补所有缺件的宽松上界|','|---|---:|---:|---:|---:|---:|']
    for l,v in leagues.items():
        summary.append(f"|{LEAGUES[l]}|{v['total']}|{v['prerequisites']}|{v['pairs']}|{v['photos_only_ceiling']}|{v['optimistic_ceiling']}|")
    summary+=['','配对按同联赛、同季、不同主色且每家限用一次。若有 n 家可能合格，已知最多同色的球队数为 m，则上界为 min(⌊n/2⌋, n−m)。允许另外补齐所有出处时，巴塞罗那已知是当季红蓝等宽条纹，其他未定身份均取最乐观情况，五联赛上界合计 48 对。这个上界只约束数学可能性。已有 4 对逐对复验了队名、赛区和颜色。','',
        '本轮在登记后读取馆藏访问规则。该站为 ChatGPT-User 明确规定 Disallow: /。本次没有遍历球队目录或下载实物照片，98 家均记整季覆盖未知，已查全而无合适条目的球队为 0 家。先前已见的佛罗伦萨 s67503 保留投稿名 Duncan 和日期 2019-02-18，另一次投稿为单场袖章款。两者均不增加独立合格球队。佛罗伦萨原缺邻季正式款。出处表保留俱乐部及联赛原来源和未确定项。[馆藏访问规则](https://www.oldfootballshirts.com/robots.txt) · [已曝光的佛罗伦萨条目](https://www.oldfootballshirts.com/en/teams/f/fiorentina/old-fiorentina-football-shirt-s67503.html)','',
        '这轮只解决材料选择问题。Qwen 的自由回答、Head、MLP 和 token 原值均无。以后停止对这一馆藏的批量查询及单纯加照片的测试，样本门仍为 24 对。下一项材料拟查同种普通菜豆不同具名品种的成熟干籽种皮，固定部位和状态，限制无色名提示的真实名称，核对不同收藏或独立观察。中心以种皮、dry bean 等查重，Phaseolus 命中既有同种花果题；种皮材料容量需另行冻结。USDA 观察记录区分种皮底色与花纹色，国际种质描述符单列花纹及多个颜色，两个字段并非两份独立观察。[USDA 逐份观察示例](https://npgsweb.ars-grin.gov/gringlobal/accessiondetail?id=1050302) · [豆类种质描述符](https://genebanks.cgiar.org/resources/publications/key-access-and-utilization-descriptors-for-bean-genetic-resources/)','',
        '[原题、渠道缺件和馆藏范围](case_results.jsonl) · [98 家外部实物证据回放](物品原值-3D.html)']
    (OUT/'研究结果.md').write_text('\n'.join(summary)+'\n',encoding='utf8')
    log=f"{datetime.now(timezone.utc).isoformat()} registered parents 2, source policy checked, enumerated 0/98, metadata reconciled 98/98; certified 4, photos-only ceiling 4, all-evidence ceiling 48, model runs 0.\n"
    (OUT/'output.log').write_text(log,encoding='utf8')
    print(log,flush=True)

if __name__=='__main__':
    run()
