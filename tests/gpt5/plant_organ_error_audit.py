"""Test whether a wrong flower/fruit answer coincides with the other organ of the same plant."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import re
import shutil
import sys
from urllib.parse import urlencode
from urllib.request import Request
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

BASE=ROOT/'tests/gpt5/result/plant_alias_organ_v1';OUT=BASE/'organ-error-audit';ENTRY=ROOT/'tests/gpt5/plant_organ_error_audit.py'
METHOD='plant-paired-organ-error-audit.v1'
RULES=dict(population='Reuse only previously measured, four-way alias-recognized species. Categorize every completed colour probe in each measured stage and word form. Analyze no activation and no previously unmeasured cases. This secondary protocol was designed after viewing discovery aggregate gates; no new independent species. Reference sets remain the originals.',
    question='Among wrong full answers, does the single word belong to the reference set for the OTHER organ of the SAME species? With disjoint organ lists this is distinct from a recorded target match. Separate wrong words compatible with the counterpart, words outside both, true pairwise swaps, and both organs receiving an identical word. Do not recode basic colour synonyms except grey=gray or strip punctuation.',
    control='For each wrong row with a completed exact lowercase word, compare its own opposite-organ set against every OTHER recognized species in the same cohort with equally many listed opposite-organ colours, whose opposite-organ set has no overlap with the focal target reference. Require >=3 comparator genera for that row. Baseline is the fraction of those sets containing the observed word. E=own hit minus baseline. Average eligible rows within genus and then across genera. No comparison across cohorts.',
    criterion='Report per alias/frame, separately for discovery and held. Evidence of specific counterpart enrichment requires >0 lower endpoint of a two-sided 99% percentile bootstrap of whole-genera mean E (20000 replicates, fixed seed), >=12 matched genera and >=70% of the completed wrong answers eligible in each of four HELD panels. Do not turn a weak null, low power, or a reference mismatch into proof of how the model bound the organs.')

def read(p):return json.loads(p.read_bytes())
def lines(raw):return [json.loads(row) for row in raw.splitlines()]
def init(token):
    checked_dir(OUT,32*2**20,operation='器官错误的正式查重与诊断口径冻结')
    c=Client(token_file=token);history=[]
    for kind,q in [('runs',dict(method=METHOD)),('runs',dict(q='器官混淆')),('runs',dict(q='部位串色')),('history',dict(q='器官混淆'))]:
        d=c.request('/'+kind+'?'+urlencode(q|dict(limit=25)))
        history.append(dict(kind=kind,query=q,total=d['total'],items=[dict(id=v['id'],title=v.get('title') or v.get('plan',{}).get('title')) for v in d['items']]))
    save(OUT/'method-query.json',history)
    assert history[0]['total']==0
    save(OUT/'analysis-freeze.json',dict(rules=RULES,script_sha=file_sha(ENTRY),parent_plan=digest(read(BASE/'plan.json'))))
    print([(r['query'],r['total']) for r in history])

def compute(rows,qs,panels,original):
    saved=[];report={};rng=np.random.default_rng(314001)
    for stage,g in original['gates'].items():
        recognized=set(g['recognized']);group=[r for r in rows if r['cohort']==stage and r['noun'] in recognized and r['task']=='colour' and 'generated_ids' in r]
        assert len(group)==len(recognized)*8
        totals=Counter();counts=defaultdict(Counter);effects=defaultdict(lambda:defaultdict(list));pairs=defaultdict(dict)
        for r in group:
            q=qs[r['case_id']];n=r['noun'];part=r['part'];op='fruit' if part=='flower' else 'flower';panel=panels[n]
            tar=set(q['answers']);other=set(panel['colors'][op]);assert not tar&other
            answer='gray' if r['output']=='grey' else r['output'];proper=bool(r['eos'] and re.fullmatch('[a-z]+',answer))
            correct=proper and answer in tar;assert correct==r['correct']
            cat='correct' if correct else ('wrong_format' if not proper else ('counterpart' if answer in other else 'outside_both'))
            k=f"{r['mode']}/{r['frame']}";counts[k][cat]+=1;totals[cat]+=1
            pairs[(k,n)][part]=(answer,cat)
            base=None;eligible=False;delta=None;ctl=[]
            if proper and not correct:
                ctl=[v for nn,v in panels.items() if nn in recognized and v['genus']!=panel['genus'] and
                    len(v['colors'][op])==len(other) and not tar&set(v['colors'][op])]
                if len(ctl)>=3:
                    eligible=True;base=sum(answer in v['colors'][op] for v in ctl)/len(ctl);delta=float((answer in other)-base)
                    effects[k][panel['genus']].append(delta)
            saved.append(dict(case_id=r['case_id'],family_id=r['family_id'],noun=n,cohort=stage,input=r['input'],output=r['output'],
                primary_correct=correct,category=cat,other_organ=op,other_reference=sorted(other),target_reference=sorted(tar),controls=len(ctl),
                eligible=eligible,control_mean=base,effect=delta,source_run_id=r['run_id']))
        for (k,n),vv in pairs.items():
            a,b=vv['flower'],vv['fruit'];counts[k]['pairs']+=1;totals['pairs']+=1
            for cond,name in ((a[1]==b[1]=='counterpart','two_way_swaps'),(a[0]==b[0],'identical_word')):
                counts[k][name]+=int(cond);totals[name]+=int(cond)
        detail={}
        for k,row in counts.items():
            eff=effects[k];x=np.asarray([np.mean(v) for v in eff.values()]);denom=sum(row[t] for t in ('counterpart','outside_both'))
            coverage=sum(map(len,eff.values()));ci=np.quantile(x[rng.integers(len(x),size=(20000,len(x)))].mean(-1),[.005,.995]).tolist() if len(x) else None
            detail[k]=dict(counts=dict(row),wrong_valid=denom,matched=coverage,matched_genera=len(x),effect=float(x.mean()) if len(x) else None,
                ci99=ci,passes=bool(len(x)>=12 and coverage>=.7*denom and ci and ci[0]>0))
        report[stage]=dict(recognized=len(recognized),counts=dict(totals),panels=detail,passed=len(detail)==4 and all(v['passes'] for v in detail.values()))
    return saved,report

def run(token):
    c=Client(token_file=token);parent=read(BASE/'closeout.json');src=Path(parent['work']);p0=read(src/'protocol.json');freeze=read(OUT/'analysis-freeze.json')
    assert freeze==dict(rules=RULES,script_sha=file_sha(ENTRY),parent_plan=digest(p0))
    parent_id=parent['run'];root_proof=c.request('/runs/'+parent_id+'/receipt?verify=true')
    assert root_proof['readback_verified'] and root_proof['receipt_sha256']==parent['receipt']
    p=p0|dict(title='认得物种后答错花色或果色：同物种另一器官色与匹配属对照',objective='答错的词是否特别指向这一物种另一器官的有据颜色？',principle=RULES['control'],
        criteria=RULES['criterion'],hypothesis='错误回答在本物种另一器官色上比等大小的其他物种参照集更集中。',alternatives='常见颜色、训练和标注覆盖或信息不足解释重合。',
        analysis=dict(method_version=METHOD,selection=RULES,scoring_sha256=digest(RULES),code_sha256=file_sha(ENTRY),required_artifact_roles=['case_results','questions','results']),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['analyze'])
    validate_plan(p);rid='organ-error-'+digest(p)[:22];ackfile=OUT/'closeout.json'
    if ackfile.exists():assert read(ackfile)['run']==rid;return
    pf=c.preflight(p);assert any(m['run_id']==parent_id and m['suggestion']=='reuse_acquisition' for m in pf['matches'])
    save(OUT/'preflight.json',pf);save(OUT/'protocol.json',p);save(OUT/'registration.json',c.start(pf,rid,'analysis_only','只读同一批已识别物种的归档回答，首次对照本物种另一器官与等大小其他属的颜色参照，并保留双向颠倒和两器官同答。',parent_id))
    def fetch(receipt,n):
        a=next(v for v in receipt['artifacts'] if v['name']==n)
        with c.http.open(Request(c.base+'/api/test-archive/objects/'+a['sha256'],headers=c.auth),timeout=120) as f:b=f.read(a['size']+1)
        assert len(b)==a['size'] and hashlib.sha256(b).hexdigest()==a['sha256'];return b
    shrink=dict(run_id=rid,source_run=parent_id,state='failed');saved=[]
    shutil.copyfile(ENTRY,OUT/'test.py');save(OUT/'reproducibility.json',dict(source=parent_id,receipt=root_proof['receipt_sha256'],code=file_sha(ENTRY),new_cases=0))
    try:
        raw=fetch(root_proof,'questions.jsonl');(OUT/'questions.jsonl').write_bytes(raw);questions={r['case_id']:r for r in lines(raw)}
        from io import BytesIO
        from zipfile import ZipFile
        with ZipFile(BytesIO(fetch(root_proof,'reference-facts.zip'))) as z:panel={v['taxon']:v for v in lines(z.read('panel.jsonl'))}
        original=json.loads(fetch(root_proof,'conclusion.json'));out,s=compute(lines(fetch(root_proof,'case_results.jsonl')),questions,panel,original)
        saved=[r|dict(run_id=rid) for r in out];shrink.update(state='completed',stages=s,scored=len(out),held_enrichment=bool(s.get('held',{}).get('passed')))
    except Exception as e:shrink['error']=repr(e)
    (OUT/'case_results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in saved),encoding='utf-8')
    (OUT/'output.log').write_text(shrink.get('error','Reused verified archived outputs only; original scores reproduced.'),encoding='utf-8')
    save(OUT/'conclusion.json',shrink)
    names={'protocol.json':'protocol','test.py':'script','output.log':'log','method-query.json':'evidence','reproducibility.json':'reproducibility','analysis-freeze.json':'protocol',
           'case_results.jsonl':'case_results','questions.jsonl':'questions','conclusion.json':'results'}
    if shrink['state']=='completed':
        doc=['# 错误色词是否属于同一物种的另一器官？','','只复核能完成双向辨名的物种。同一物种的花色、果色参照集合全部互不相交。判断色词是否符合这两套参照，不能把资料未列出的颜色称为物理上不可能。','',
          '| 面板 | 颜色题 | 答错且符合另一器官 | 答错且两个器官都未列 | 花果完全颠倒的配对 | 花果同答一个词的配对 |','|---|---:|---:|---:|---:|---:|']
        for stage,v in s.items():
            h=Counter(v['counts']);doc.append(f"| {stage} | {v['recognized']*8} | {h['counterpart']} | {h['outside_both']} | {h['two_way_swaps']}/{h['pairs']} | {h['identical_word']}/{h['pairs']} |")
        doc+=['','对每个错误词，比较“符合本物种另一器官”与“符合其他已识别属的同器官、同标签数参照”的差。按属聚合后，每种名字及问法分别检验。','',
              '| 面板 | 名字／问法（从0计） | 符合对照条件的错误／全部词形合格错误 | 匹配属数 | 本物种减对照 | 99% 属重采样区间 |','|---|---|---:|---:|---:|---|']
        for stage,v in s.items():
            for k,z in v['panels'].items():
                interval='无' if not z['ci99'] else ' ～ '.join(f'{y:.3f}' for y in z['ci99']);effect='无' if z['effect'] is None else f"{z['effect']:.3f}"
                doc.append(f"| {stage} | {k} | {z['matched']}/{z['wrong_valid']} | {z['matched_genera']} | {effect} | {interval} |")
        doc+=['',('满足独立留出四格的另一器官富集标准。' if shrink['held_enrichment'] else '未达到独立留出四格共同富集门，无法据此确认“把花与果弄反”为稳定机制。'),
              '多个问法和名字反复测量同一物种，不能作为独立新增物种。即使错误词与另一器官相符，也可能由物种或色词先验造成。原题和 B39 回放见父运行 '+parent_id+'。']
        (OUT/'错误色词与另一器官.md').write_text('\n'.join(doc)+'\n',encoding='utf-8')
        (OUT/'organ-error-summary.md').write_bytes((OUT/'错误色词与另一器官.md').read_bytes());names['organ-error-summary.md']='derived'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in names.items() if (OUT/n).exists()]))
    proof=c.submit(rid,OUT/'archive-files.json',shrink['state'],json.dumps(shrink,ensure_ascii=False));assert proof['readback_verified']
    for n in ['case_results.jsonl','conclusion.json']:assert fetch(proof,n)==(OUT/n).read_bytes()
    save(ackfile,dict(run=rid,receipt=proof['receipt_sha256'],parent=parent_id,state=shrink['state'],evidence=proof['evidence_status'],cases=len(saved),artifacts=len(proof['artifacts'])))
    print(rid,shrink['state'],len(saved))
    if shrink['state']!='completed':raise RuntimeError(shrink['error'])

if __name__=='__main__':{'init':init,'run':run}[sys.argv[1]](Path(sys.argv[2]))
