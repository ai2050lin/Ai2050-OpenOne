"""Does the relative shift toward the measured colour survive identical numeric cues on other extracts?"""
from itertools import combinations
from pathlib import Path
from urllib.parse import urlencode
from collections import Counter
import sys
import shutil
import numpy as np
from pigment_ph_qwen import ROOT,OUT as BASE,PH,TABLE,ACTIVE,native,rows,write_lines,save,read,digest,file_sha,checked_dir,validate_plan
from pigment_ph_write import OUT as PARENT,Client,render,PAGE
from flag_band_sources import COLORS
OUT=BASE/'specificity';ENTRY=Path(__file__).resolve()
METHOD='real-ph-word-shift-wrong-ingredient.v1'
WHY='在已存 54 道真实问答上，按相同 pH 数字分别隐藏物名、改成其他真实物名，检验已见的向参考色移动有多少依赖物名，并逐一核对 token 等长对。'
RULE=dict(primary='For the three actual materials and two wordings use pH 7.0 -> 10.1; physical hue at the higher state versus the lower state determines axis, fixed before reading the controls. Compute target-minus-other for each state, then difference between states. On this very same axis difference scores from the matching material, both pre-specified wrong materials and pH-only. All scores are archived first-token logsumexp over frozen capitalization/space alternatives from the same output vocabulary. Record strict comparisons to each of 3 controls, ties fail. Require positive shift and strict wins against all three to call a descriptive material advantage. No statistical independence for frames or pairings. Sign is not correctness of free answers. Preserve all wrong-materials and every negative. Prior six selected-case answers and capitalized two-token decompositions were opened; aggregate variant margin and cue contrasts were not used to select pairs.',
    positional='Secondary census: unordered pairs from all six conditions in ascending pH, separately per material/frame. Only different physical reference colours with BOTH in the original eleven, BOTH ingredient and endpoint landmarks and total token lengths equal within each of four arms. One primary comparison does not gain independence from appearing again in this census. Keep all exclusions (including absent magenta, unchanged labels, positional violations). Report count and strict wins each frame, by material, as descriptive results only. Same absolute positions control length within an arm, not identity or token content, and may differ across arms. No new GPU calls, causal links or model training. Retain original case IDs and per-arm margins for replay.')

def freeze(token):
    cl=Client(token_file=token);checked_dir(OUT,80*2**20,operation='等长与错配物名复算')
    hits=[]
    for key,v in [('method',METHOD),('method','measured-extract-b39-direct-margin.v1'),('q','错配物名'),('q','提取液')]:
        res=cl.request('/runs?'+urlencode({key:v,'limit':50}));hits.append(dict(term=v,total=res['total'],items=[i['id'] for i in res['items']]))
    assert hits[0]['total']==0
    parents={}
    for folder in (BASE,PARENT):
        prior=read(folder/'closeout.json');proof=cl.request('/runs/'+prior['run']+'/receipt?verify=true')
        assert proof['readback_verified'] and proof['receipt_sha256']==prior['receipt']
        parents[prior['run']]=prior['receipt']
    w=ROOT/read(BASE/'closeout.json')['work']
    hashes={n:file_sha(w/n) for n in ('questions.jsonl','case_results.jsonl','protocol.json','references.json')}
    assert all(read(BASE/'readback.json')[n]==v for n,v in hashes.items())
    save(OUT/'history.json',dict(hits=hits,parents=parents,new_validation=WHY,files=hashes))
    proto=read(w/'protocol.json');p=proto|dict(title='颜色分差属于这个物名吗？相同 pH 原题的缺名、错配物名与等长对照',objective=WHY,criteria=RULE['primary'],hypothesis='真实材料的颜色分差移动有时可由无物名的相同条件预测。',principle=RULE['positional'],alternatives='共同数值提示、物名先验、拼写及读出位置影响不同。',entrypoint_sha256=file_sha(ENTRY),analysis=dict(method_version=METHOD,code_sha256=file_sha(ENTRY),selection=dict(rules=RULE,history=file_sha(OUT/'history.json')),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p);check=cl.preflight(p);save(OUT/'preflight.json',check)
    assert not any(x.get('suggestion')=='reuse_results' for x in check['matches'])
    reg=cl.start(check,'extract-ph-specific-'+digest(p)[:18],'analysis_only',WHY,read(BASE/'closeout.json')['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py');shutil.copyfile(w/'questions.jsonl',OUT/'questions.jsonl');print(reg['id'],flush=True)

def compute():
    w=ROOT/read(BASE/'closeout.json')['work'];pr=read(OUT/'protocol.json');h=read(OUT/'history.json')
    assert pr['entrypoint_sha256']==file_sha(ENTRY) and all(file_sha(w/n)==v for n,v in h['files'].items())
    rs=rows(w/'case_results.jsonl');qs=rows(w/'questions.jsonl');assert [r['case_id'] for r in rs]==[q['case_id'] for q in qs]
    raw={(q['frame'],q['noun'],q['ph']):(q,r) for q,r in zip(qs,rs)}
    output=[];primary=[];items=[]
    for n in ACTIVE:
        for fr in (0,1):
            for l,u in combinations(range(len(PH)),2):
                lo,hi=PH[l],PH[u];c0,c1=TABLE[n][l],TABLE[n][u]
                primary_pair=(lo,hi)==('7.0','10.1');same=c0==c1;unknown=c0 not in COLORS or c1 not in COLORS
                why=['same physical hue'] if same else []
                if unknown:why.append('missing archived hue score')
                arms={};equal=True
                for name in (n,None,*[m for m in ACTIVE if m!=n]):
                    a,ra=raw[fr,name,lo];b,rb=raw[fr,name,hi]
                    eq=a['landmarks']==b['landmarks'] and len(a['input_ids'])==len(b['input_ids']);equal &= eq
                    margin=[] if unknown else [float(v['color_scores'][COLORS.index(c1)]-v['color_scores'][COLORS.index(c0)]) for v in (ra,rb)]
                    arms[name or 'without ingredient']=dict(ids=[a['case_id'],b['case_id']],positions=[a['landmarks'],b['landmarks']],lengths=[len(q['input_ids']) for q in (a,b)],margin=margin,delta=margin[1]-margin[0] if margin else None,equal=eq)
                if not equal:why.append('input or landmark positions differ')
                win=None
                if not (same or unknown):win=arms[n]['delta']>max(0,*[v['delta'] for k,v in arms.items() if k!=n])
                cid=f'{fr}/{n}/{lo}-{hi}';record=dict(case_id=cid,material=n,frame=fr,states=[lo,hi],physical=[c0,c1],primary=primary_pair,secondary=not why,secondary_exclusions=why,strict_win=win,arms=arms)
                output.append(record)
                if primary_pair:primary.append(record)
                pts=[] if same or unknown else [[j,fr,v['delta'],f"{k} · {c1} 减 {c0} 的分差变化 {v['delta']:+.6f}"] for j,(k,v) in enumerate(arms.items())]
                items.append(dict(id=cid,name=n,aliases=[cid],points=pts,text=f"问法 {fr+1} · 试液 pH {lo} → {hi} · 实录 {c0} → {c1}；等长普查 "+('符合' if not why else '、'.join(why))))
    assert len(primary)==6 and len(output)==90
    summary={}
    for fr in (0,1):
        pp=[r for r in primary if r['frame']==fr];se=[r for r in output if r['frame']==fr and r['secondary']]
        summary[str(fr)]=dict(primary=[sum(r['strict_win'] for r in pp),len(pp)],equivalent_length=[sum(r['strict_win'] for r in se),len(se)],by_material={n:[sum(r['strict_win'] for r in se if r['material']==n),sum(r['material']==n for r in se)] for n in ACTIVE})
    write_lines(OUT/'case_results.jsonl',output);save(OUT/'pair-audit.json',dict(primary=primary,exclusions=dict(Counter(reason for r in output for reason in r['secondary_exclusions'])),colours=COLORS))
    save(OUT/'conclusion.json',dict(run=read(OUT/'registration.json')['id'],panels=summary,pairs=90,scope='三个物名和两种问法，事后复算'))
    render(OUT,items,'相同试液条件下，无物名及其他物名的分差移动',['条件对照编号','问法','两色分差变化'])
    page=OUT/PAGE;limit=max(abs(p[2]) for i in items for p in i['points'])
    page.write_text(page.read_text('utf8').replace('cmin:0,cmax:r.source?4:10',f'cmin:{-limit},cmax:{limit}').replace('没有较有把握的肯定色标','相同参照色或缺少该色的归档分数'),'utf8')
    report=['# 同样的 pH 数字，换掉物名后还会推动同一颜色吗？','',
      '复用 54 道原题，未再运行模型。对每个物名固定实物高 pH 色与低 pH 色，计算 ΔM = (高色分数 − 低色分数)高 pH − (高色分数 − 低色分数)低 pH。每个色分数使用父实验已保存的多种空格和大小写 token 的 logsumexp。依次在真实物名、拿掉物名及另两个真实物名上，用同一个色词对计算。严格胜出要求真实物名的变化为正且高于全部三个对照。','',
      '|材料|问法|pH 7.0 → 10.1 真实物名|不报物名|错配一|错配二|严格胜出|','|---|---:|---:|---:|---|---|---|']
    for r in primary:
        n=r['material'];a=r['arms'];others=[k for k in a if k not in (n,'without ingredient')]
        report.append(f"|{n}|{r['frame']+1}|{a[n]['delta']:+.3f}|{a['without ingredient']['delta']:+.3f}|"+'|'.join(f"{k} {a[k]['delta']:+.3f}" for k in others)+'|'+('是' if r['strict_win'] else '否')+'|')
    report+=['','另枚举每种材料六个 pH 的所有两两组合。只在参照色确实不同、两色均有归档分数、且同一问法在四种物名条件内前后总长度及三个 token 位置均相同的组合上计分。保留因相同色、缺 magenta 或长度变化而排除的所有条目。各对共用同一批输入，分母是条件对，不能当成独立实物或实验。','']
    for fr,t in summary.items():
        p=t['primary'];q=t['equivalent_length'];report.append(f"- 问法 {int(fr)+1}。主对照严格胜出 {p[0]}/{p[1]}；等长且参照变色的条件对中严格胜出 {q[0]}/{q[1]}。")
    report+=['','相同数字在不同物名下也能改变色词竞争。这个比较检验相对特异性，无法单靠提示遮蔽或错配识别模型内部的因果部件。两种问法、三个提取物均已用于行为观察，不产生独立确认。后续须在另一个实际来源先验证同状态、同物名下的真实色词转换，再确定是否具备神经元干预的行为基础。','',
         '[逐条件对与错配分差 3D]('+PAGE+') · [全部对照和未入组原因](case_results.jsonl)']
    (OUT/'研究结果.md').write_text('\n'.join(report)+'\n','utf8');print(summary,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    else:compute()
