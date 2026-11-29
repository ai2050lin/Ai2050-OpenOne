"""Verified readouts and full-answer comparisons for two Italian race identities."""
from hydration_review import PAGE, render as render_native
from jersey_country import COUNTRY, NEW, TARGET, TITLE, URLS, previous, read, save, lines
from jersey_review import ROLE_CN

RACES={'giro':'环意','tirreno':'双海赛','tour':'环法','vuelta':'环西','italy':'只给意大利','spain':'只给西班牙','france':'只给法国','none':'未给赛事'}
SEARCHES=[['双海赛总成绩领骑衫',2],['环西积分领骑衫',2],['Tirreno-Adriatico',7]]
FORMS=['类别名','类别释义']

def render(w):
    def aliases(q):
        race=q['race']
        return [RACES[race]+ROLE_CN[q['role']]+'领骑衫', {**NEW,**previous.RACES}.get(race,'未给赛事'),q['rank']]
    def context(q):
        return ' · '.join([RACES[q['race']],ROLE_CN[q['role']],'已归档同题' if q['source_run'] else '本轮新测'])
    render_native(w,title=TITLE,question_count=56,reference='2025 赛事实物参照',
        label=lambda q:(FORMS[q['form']],previous.POSITIONS),extra_aliases=aliases,context=context)
    save(w/'replay-profile.json',dict(count=56,positions=previous.POSITIONS,searches=SEARCHES))

def report(w,interpretation):
    s=read(w/'conclusion.json')
    answers={(r['race'],r['role'],r['form']):r for r in lines(w/'case_results.jsonl')}
    def raw(race,role,form):
        r=answers[race,role,0 if role=='none' else form]
        return r['output'].replace('|','／').replace('\n','↵')+('' if r['eos'] else '（截断）')
    doc=['# '+TITLE,'',
        '2025 年男子赛事，同一份英文问卷只换赛事名或所属国家。总成绩、积分、最佳青年各用类别名和释义问一次。新测双海赛、环西以及只给意大利、西班牙、法国的条件，共 35 个输入。环法、环意及赛事未指定的 21 道原题，按原题号、完整输入和原场哈希复用。此前已看过这套问法和环意错误，双海赛、环西及国家代称的回答是在冻结后取得。国家指赛事归属；当届出发地可以跨国。',
        '',f"模型为本地 Qwen3-14B BF16，新增 {s['natural_new']}/35、复用 {s['natural_reused']}/21 个回答自然结束。四个赛事各有三类服装；类别名与释义是对同一件衣服的重复提问。模型收到的问题不含参照色、选项、图片或示例。",'',
        '|排名表述|对象|总成绩实答|积分实答|最佳青年实答|缺排名实答|实物参照（依次）|','|---|---|---|---|---|---|---|']
    for form in (0,1):
        for race in ('giro','tirreno','italy','vuelta','spain','tour','france','none'):
            expected='／'.join(TARGET[race][k] for k in previous.ROLES) if race in COUNTRY else '无'
            doc.append('| '+' | '.join([FORMS[form],RACES[race],*[raw(race,k,form) for k in [*previous.ROLES,'none']],expected])+' |')
    doc+=['','下表每格是“实际命中数／该面板服装数（这种线索组合的最优固定答案上限）”。上限看过实物参照后计算。例如意大利两个赛事的总成绩衫颜色有别，同国且同排名永远猜同一色，最多命中五件。对照原答按同条件重复计分；无法解析的样本在逐题记录保留。','',
        '|排名表述|范围|具名加排名|国家加排名|只给国家|只给赛事|只给排名|均未指定|','|---|---|---|---|---|---|---|---|']
    for p in s['panels']:
        for key,name in [('italy','意大利'),('all','四项赛事')]:
            group=p[key];n=group['n']
            cells=[FORMS[p['form']],name,f"{group['named']}/{n}"]
            for k in ('country_role','country','event','role','neither'):
                v=group['controls'][k];cells.append(f"{v['hits']}/{n}（{v['bound']}/{n}，未识别 {v['missing']}）")
            doc.append('| '+' | '.join(cells)+' |')
    doc+=['','## 预测、反例与下一步','',interpretation,'',
        '原生记录逐题覆盖赛事名末、排名栏末、问题末、回答前。每处有 5,120 维嵌入、B20 的 MLP 写入前／写入量／写入后、B39 块后残差。逐题核对首步全词表首选、生成词元、原答、B20 相加并舍入后的每一维；还核对了 21 道复用原场的源分片及行号。3D 可锁定色标、点选原值；B39 门控未采集，控件给出缺测原因。','',
        '[逐题 3D 回放](物品原值-3D.html) · [原始回答](case_results.jsonl)','',
        '实物依据。'+' · '.join(f'[{label}]({url})' for label,url in [('双海赛 2025 终场公告',URLS['tirreno']),('双海赛 2025 规程',URLS['tirreno_rules']),('环西 2025 领骑衫',URLS['vuelta']),('环意领骑衫',previous.SOURCES['giro']),('环法规则',previous.SOURCES['tour'])])]
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
