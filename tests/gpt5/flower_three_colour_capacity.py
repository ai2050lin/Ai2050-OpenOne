"""Count independent new genera containing three externally corroborated flower colours."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT/'tests/gpt5_temp'), str(ROOT)]
from flower_rectangle_material import MAT, B, checked_dir, digest, file_sha, read, save, validate_plan, Client
from flower_cross_statistics import has_cue
from fruit_history_match import exact_power
from readback_produce_state import verify

OUT = MAT.parent.parent/'flower_three_colour_capacity_v1'
ENTRY = Path(__file__).resolve()
METHOD = 'corroborated-within-genus-three-hues-material.v1'
RULE = dict(
    question='能否在从未用于前述模型面板的属中，找到三个同属、三个异色、均有至少两个来源一致支持的真实物种，独立检验物种知识？',
    source='Use the complete approved 269720-name crosswalk. Its eligibility covers prior exposed and reserved panels, USDA ambiguity, synonym-only names, missing or contradictory hue, colour roots, and syntactic name. Additionally remove every genus and every exact epithet of all 72 later quartets. Apply expanded Latin cue screen to both words. Require two or more nonempty observations agreeing on one basic colour. A repeated cross-database report is not an independent specimen or spectrum.',
    matching='Count all unique genera with >=3 corroborated hues, then all triples of distinct species and distinct hues sharing the exact space-prefixed epithet token length in the local frozen tokenizer and with English Zipf range <=1.5. Predefine global exposures and same three rules for all hues. Exact same token length; future model prompts must separately verify token identity at their actual positions. Report unrestricted and strict genus upper bounds, exact strict triple count, colour combinations and a constructive non-overlapping packing. Up to 32 deterministic greedy attempts, one trio per genus, no epithet twice, strict first; pick the maximum length, tie by deterministic order. Do not use model responses in selection.',
    readiness='At least 72 globally disjoint triples for three panels of 24, cut to 24/24/24 by a fixed hash. If strict genus upper bound below 72, no experiment under this design. If only the lower bound falls short, report packing uncertainty. No cutoff change, no mixing one-source data. This only measures external capacity; no Qwen trial or native field. Three different real hues within one genus limit any constant genus guess to at most 1/3 per triple. Illustrate one-sided .025 sign-test power at .80 for 24 independent genera; a compound behavioral decision needs its own power calculation.')

def prepare(token):
    checked_dir(OUT, 50*2**20, operation='三种花色同属材料容量查重')
    client = Client(token_file=token)
    history = []
    for field,query in [('method',METHOD),('q','同属'),('q','三个异色'),('q','种加词'),('q','部位'),('q','别名')]:
        result = client.request('/runs?'+urlencode({field:query,'limit':12}))
        history.append(dict(query=[field,query],total=result['total'],hits=[dict(run=r['id'],title=r.get('title')) for r in result['items']]))
    save(OUT/'history.json',history)
    if history[0]['total']:
        raise RuntimeError('An existing run uses this method; inspect it and resume by ID.')
    parent = read(MAT/'conclusion.json')['run']
    ack = client.request('/runs/'+parent+'/receipt?verify=true')
    assert ack['readback_verified'] and not ack['missing_core_roles']
    files = {r['name']:r['sha256'] for r in ack['artifacts']}
    hashes = {n:file_sha(MAT/n) for n in ('source-crosswalk.jsonl.gz','panel.json','questions.jsonl.gz','protocol.json')}
    assert all(files[n]==h for n,h in hashes.items())
    save(OUT/'parent.json',dict(run=parent,receipt=ack['receipt_sha256'],files=hashes))
    plan=read(MAT/'protocol.json')
    code=file_sha(ENTRY)
    dependencies = {n:file_sha(ROOT/n) for n in ['tests/gpt5/flower_cross_statistics.py','tests/gpt5/flower_species_pair.py']}
    rule=RULE|dict(parent_files=hashes,dependencies=dependencies,lookup_sha=file_sha(OUT/'history.json'))
    plan.update(title='三种真实异色花能否在同一新属内对照：跨来源一致的材料容量',objective=RULE['question'],
        hypothesis='至少可组出三批各 24 个新属，各属中三种花色各不相同且有跨库依据。',principle=RULE['matching'],
        criteria=RULE['readiness'],alternatives='属数不足、少数种加词反复出现、颜色只见于一库或词形泄漏。',entrypoint_sha256=code,
        analysis=dict(method_version=METHOD,selection=rule,code_sha256=code,scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan)
    pf=client.preflight(plan);save(OUT/'preflight.json',pf);save(OUT/'protocol.json',plan)
    assert any(r['run_id']==parent and r['suggestion']=='reuse_acquisition' for r in pf['matches'])
    rid='flower-three-hue-capacity-'+digest(plan)[:20]
    reg=client.start(pf,rid,'analysis_only','复用逐物种全量资料；首次要求每个新属都提供三种相异花色、每种均跨库一致、词形与训练面板独立。',parent)
    save(OUT/'registration.json',reg)
    print('Registered',reg['id'],flush=True)

def read_inventory():
    from transformers import AutoTokenizer
    from wordfreq import zipf_frequency
    from flower_rectangle_material import COLORS
    plan=read(OUT/'protocol.json')
    assert plan['entrypoint_sha256']==file_sha(ENTRY)
    for name,h in plan['analysis']['selection']['parent_files'].items(): assert file_sha(MAT/name)==h
    for name,h in plan['analysis']['selection']['dependencies'].items(): assert file_sha(ROOT/name)==h
    old=[cell for q in read(MAT/'panel.json') for cell in q['cells']]
    blocked_g={q['genus'] for q in old};blocked_e={q['epithet'] for q in old}
    by=defaultdict(list);count=Counter()
    with gzip.open(MAT/'source-crosswalk.jsonl.gz','rt',encoding='utf8') as inp,gzip.open(OUT/'case_results.jsonl.gz','wt',encoding='utf8') as dest:
        for line in inp:
            name,reason,refs=json.loads(line)
            if reason=='eligible':
                g,e=name.split();values={v for v in refs.values() if v}
                if g in blocked_g:reason='earlier quartet genus'
                elif e in blocked_e:reason='earlier quartet epithet'
                elif has_cue(name):reason='additional Latin colour stem'
                elif len([v for v in refs.values() if v])<2:reason='single source'
                elif len(values)!=1 or not values.issubset(COLORS):reason='incompatible observations'
                else:
                    col=next(iter(values));by[g].append(dict(name=name,e=e,color=col,refs=refs))
            count[reason]+=1
            dest.write(json.dumps([name,reason,refs],separators=(',',':'))+'\n')
    assert sum(count.values())==269720
    potential={g:sp for g,sp in by.items() if len({s['color'] for s in sp})>=3}
    words=sorted({r['e'] for sp in potential.values() for r in sp})
    assert file_sha(B.MODEL/'tokenizer.json')==plan['acquisition']['tokenizer_sha256']
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    return potential, words, tok, count, by, zipf_frequency

def collect():
    checked_dir(OUT,50*2**20,operation='按同属三色枚举外部实物材料')
    assert read(OUT/'registration.json')['state']=='running'
    potential,words,tok,count,by,frequency=read_inventory()
    ids=tok([' '+w for w in words],add_special_tokens=False).input_ids if words else []
    length={w:len(t) for w,t in zip(words,ids)};freq={w:frequency(w,'en') for w in words}
    hue_counts=Counter();ties=defaultdict(list)
    for g,sp in sorted(potential.items()):
        for item in sp:
            item['tokens']=length[item['e']];item['zipf']=freq[item['e']]
        for a,b,c in combinations(sorted(sp,key=lambda r:r['name']),3):
            triple=(a,b,c);colors=tuple(sorted({q['color'] for q in triple}))
            if len(colors)!=3 or len({q['tokens'] for q in triple})!=1 or max(q['zipf'] for q in triple)-min(q['zipf'] for q in triple)>1.5:continue
            hue_counts['/'.join(colors)]+=1;ties[g].append(triple)
    best=[]
    for seed in range(32):
        used=set();result=[]
        for g in sorted(ties,key=lambda g:(len(ties[g]),digest([seed,g]))):
            valid=[t for t in ties[g] if all(q['e'] not in used for q in t)]
            if not valid:continue
            tri=min(valid,key=lambda t:digest([seed,[q['name'] for q in t]]))
            result.append(dict(genus=g,cells=tri));used.update(q['e'] for q in tri)
        if len(result)>len(best):best=result
    best.sort(key=lambda r:digest([3154,r['genus']]))
    ready=len(best)>=72
    for i,r in enumerate(best):r['stage']=('discovery','confirm','independent')[i%3] if ready and i<72 else 'material only'
    assert len({q['e'] for r in best for q in r['cells']})==len(best)*3
    save(OUT/'panel.json',best)
    rep=dict(run=read(OUT/'registration.json')['id'],state='completed',all_names=sum(count.values()),leaves=count,
        eligible_names=sum(map(len,by.values())),eligible_genera=len(by),three_hue_genera=len(potential),strict_genus_upper=len(ties),
        exact_strict_trios=sum(hue_counts.values()),disjoint_lower=len(best),distinct_hue_triples=dict(hue_counts),ready=ready,model_forwards=0,
        panel_sha=digest(best),nominal_power=exact_power(24,.8),field_reason='外部参考资料的材料计数，未执行模型前向。')
    save(OUT/'conclusion.json',rep)
    msg=(f"检索并复用了 {rep['all_names']:,} 个标准化植物名称的外部资料，排除先前涉及或封存的属、种加词、已知颜色词根和缺少跨库支持的物种。余下 {rep['eligible_names']:,} 个物种，分属 {rep['eligible_genera']:,} 个属。其中 {len(potential)} 个属含至少三种有跨库支持的不同花色。加入种加词分词等长、词频差至多 1.5 后，共有 {sum(hue_counts.values())} 个三元组，覆盖 {len(ties)} 个属；进一步要求种加词也跨组互不复用，实际选出 {len(best)} 个属。事前要求三批各 24 属。")
    reason='容量通过，可以另行登记模型行为验证。' if ready else ('严格条件下可用属数的上界就小于 72，当前资料不能支持预定三批试验。' if len(ties)<72 else '已找到的无重叠组数不足，最大打包数仍待检验。')
    saved='\n'.join('、'.join(q['name']+' ('+q['color']+')' for q in r['cells']) for r in best[:3]) or '无'
    text='# 同一属里三种真实异色花的独立材料容量\n\n'+msg+reason+'\n\n每个属三种花色均不相同，只猜一个属内常见色至多答对三分之一。该结论来自材料构造。两个数据库一致仍可能共用观察来源。此次模型前向次数为零，已保存完整的排除表与带出处的逐物种资料。\n\n'+saved+'\n'
    (OUT/'同属三种真实花色-材料核查.md').write_text(text,encoding='utf8')
    (OUT/'output.log').write_text(msg+'\n'+reason+'\n',encoding='utf8')
    print(msg,reason,flush=True)

def archive(token):
    c=Client(token_file=token);s=read(OUT/'conclusion.json');rid=s['run']
    shutil.copyfile(ENTRY,OUT/'test.py');shutil.copyfile(MAT/'questions.jsonl.gz',OUT/'questions.jsonl.gz')
    roles={'test.py':'script','questions.jsonl.gz':'questions','protocol.json':'protocol','case_results.jsonl.gz':'case_results','conclusion.json':'results','output.log':'log','preflight.json':'reproducibility','parent.json':'reproducibility','history.json':'reproducibility','panel.json':'evidence','同属三种真实花色-材料核查.md':'derived'}
    want={n:file_sha(OUT/n) for n in roles}
    spec=dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='important') for n,role in roles.items()])
    save(OUT/'archive-files.json',spec)
    c.submit(rid,OUT/'archive-files.json','completed','新属内三种花色的严格材料容量、逐物种排除和无模型原场的原因。')
    ack=c.request('/runs/'+rid+'/receipt?verify=true')
    assert ack['readback_verified'] and not ack['missing_core_roles'] and {a['name']:a['sha256'] for a in ack['artifacts']}==want
    with ThreadPoolExecutor(max_workers=3) as pool:
        done=dict(zip([a['name'] for a in ack['artifacts']],pool.map(lambda a:verify(c,OUT,a),ack['artifacts'])))
    assert done==want;save(OUT/'readback.json',done)
    dup=next(m for m in c.preflight(read(OUT/'protocol.json'))['matches'] if m['run_id']==rid)
    assert any(i['id']==rid for i in c.request('/runs?'+urlencode(dict(method=METHOD,limit=10)))['items'])
    close=dict(run=rid,artifacts=len(done),review=ack['evidence_status'],missing=ack['missing_core_roles'],receipt=ack['receipt_sha256'],duplicate=dup);save(OUT/'closeout.json',close)
    print('Read back',len(done),'objects',rid,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='collect':collect()
    elif sys.argv[1]=='archive':archive(sys.argv[2])
