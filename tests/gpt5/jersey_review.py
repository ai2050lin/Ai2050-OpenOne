"""Jersey name index, observed role-by-race tables, and raw-value replay."""
from hydration_review import PAGE,render as render_native
from jersey_colour import RACES,POSITIONS,SOURCES,TITLE,read,save

RACE_CN={'tour':'环法','giro':'环意','none':'赛事未指定'}
ROLE_CN={'gc':'总成绩','points':'积分','youth':'最佳青年','none':'类别未指定'}
SEARCHES=[['环法总成绩领骑衫',4],['环意积分领骑衫',4],['Tour de France',14]]

def aliases(q):
    race,role=q['race'],q['role']
    return [RACE_CN[race]+ROLE_CN[role]+'领骑衫',RACES.get(race,'赛事未指定'),q['rank']]

def render(w):
    def label(q):return ('类别名' if q['form']==0 else '类别释义')+' · '+ROLE_CN[q['role']],POSITIONS
    render_native(w,title=TITLE,question_count=42,label=label,reference='2025 领骑衫主布料参照',extra_aliases=aliases,
                  context=lambda q:RACE_CN[q['race']]+' · '+ROLE_CN[q['role']])
    save(w/'replay-profile.json',dict(count=42,positions=POSITIONS,searches=SEARCHES))

def report(w,interpretation):
    s=read(w/'conclusion.json')
    def safe(v):return v.replace('|','\\|').replace('\n','↵')
    doc=['# '+TITLE,'','2025 年成年男子环法与环意，问总成绩、积分、青年三个类别领骑衫的主布料颜色。每件实物有两个类别表述、两个问法，共六件衣服、24 道身份完整题，另有 18 道缺少赛事、缺少类别或两者都缺的对照。来源为两项赛事官方说明、当届报道与规程。环意积分衫同时接受赛事官方色名 cyclamen/ciclamino 和该届穿着者车队使用的 purple。浅近色词另列。两套句式、评分与预报全部于生成前冻结，第二句式用于检验措辞推广，两赛、三类别和衣服数各自计数。模型只收到不含色名和选项的英文问题。','',
         f"本地 Qwen3-14B BF16，42 道原题中 {s['natural_ends']}/42 自然结束。经中心主题和方法查重、父运行回执及产物哈希核对。开放目录和私有元数据有预算和可见性限制。",'',
         '|问法|排名表述|两因素命中（六件）|只给赛事|只给排名|两者均缺|预定行为门|','|---|---|---:|---:|---:|---:|---|']
    for p in s['panels']:
        def control(k):
            e=p['controls'][k];return f"{e['correct']}/6（缺 {e['unscored']}）"
        doc.append('| '+' | '.join([str(p['frame']+1),('类别名','类别释义')[p['form']],str(p['hits'])+'/6',*[control(k) for k in ('race','role','neither')],'通过' if p['passed'] else '未过'])+' |')
    doc+=['','同一对照原答按预先匹配的实物重复评分。两赛事各三件的正式颜色各不相同，若每场固定一色，最优为 2/6；同一排名固定一色，最优 4/6（最佳青年两场同为白色）。按完整自由答色评分，原答不适合解析时报告缺数。','','|问法|排名表述|排名|环法实答|环意实答|官方参照（环法／环意）|成对预测|','|---|---|---|---|---|---|---|']
    for p in s['panels']:
        for r in p['pairs']:
            doc.append('| '+' | '.join([str(p['frame']+1),('类别名','类别释义')[p['form']],ROLE_CN[r['role']],*[safe(v) for v in r['raw']],'／'.join(r['expected']),'通过' if r['correct'] else '未过'])+' |')
    doc+=['','## 结果与边界','',interpretation,'','四处原生 BF16 场逐题保留嵌入、B20 MLP 写入前／写入量／写入后和 B39 块后残差。按同题复核输入、完整输出词元、B20 加法和首步全词表首选。42 道回答共享同一快照。两个赛事和三个角色不能满足既有 24 对独立物对门，未开展注意力头、MLP 单元因果干预。','','[逐题 3D 原值](物品原值-3D.html) · [原始回答与反例](case_results.jsonl)','','比赛服装参照。'+' · '.join('['+label+']('+SOURCES[k]+')' for k,label in [('tour','环法规则'),('tour_2025','2025 环法实物报道'),('giro','环意领骑衫'),('giro_2025','2025 环意规程'),('wearer_2025','车队对积分衫的同期描述')])]
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
