"""Re-test the frozen shared and exclusive B39 sets at the same attainable native dose."""
from functools import partial
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import real_object_color_overlap as O
from real_object_color_overlap import B,N,COLORS,digest,file_sha,validate_plan,checked_dir,save,write_lines,progress
from urllib.parse import urlencode
from deploy.test_archive_client import Client,runtime_identity
ENTRY=ROOT/'tests/gpt5/real_object_color_common_dose.py';OUT=O.OUT/'common-dose'
METHOD='real-object-color-common-native-dose.v1'
RULES=dict(population='All 78 previously behavior-gated photo naming records. Same 39 senses and same wordings; no independent validation and no mineral intervention. Follow-up after examining group dose ratios. Source units and all row-specific count-matched controls are exactly the parent indices.',
  dose='For each prompt define one budget equal to 65% of the MINIMUM of the six parent native full-suppression residual norms (shared, green-only, gray-only and their three equal-size control groups). Do not amplify any group. Scale actual pre-down projection native activations of each group towards zero, gamma in [0,1]. Ten rounds of bisection based only on realized last-block residual L2, retain closest measured value. Matched signed rotation from realized delta. All six edited norms and all rotations within 5% of target, budget >=1, bitwise native restoration and same unrestricted native top required. All arms use fixed native shape 12x64. No post-hoc threshold changes.',
  metrics='Same GATE as parent for historical unrestricted naming. T=all colour vs rest log odds; D=correct green or gray vs opposite. Shared test in each colour: matched control minus shared T, and rotate minus shared T. Exclusive test: matched control minus own D, rotate minus own D and opposite exclusive minus own D. Additional specificity checks use the same dose to compare the shared and own control-corrected effects: shared T minus own T, own D minus shared D; both strictly positive required for a double dissociation. No claim of unique knowledge storage.',
  gate='For each endpoint the 99% object-bootstrap lower bound >0 and positive sign fraction >.5, >=12 and >=80% matched, in both wordings and both colours. Original object is the unit, wordings are repeated measures, full ratios and wrong cases kept. Distinguish directional causal effects from evidence the common and exclusive groups have specialized roles.')

def code():return O.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}
def setup(key):
    checked_dir(OUT,512*2**20,operation='共同原生剂量复核方案')
    parent=B.read(O.OUT/'closeout.json');src=Path(parent['work']);c=Client(token_file=key)
    searches=[]
    for end,q in [('runs',{'method':METHOD}),('runs',{'q':'共同剂量'}),('runs',{'method':'real-object-color-shared-exclusive-units.v1'}),('history',{'q':'共同剂量'})]:
        r=c.request('/'+end+'?'+urlencode(q|{'limit':40}));searches.append(dict(query=q,count=r['total'],items=[k['id'] for k in r['items']]))
    assert searches[0]['count']==0 and parent['run'] in searches[2]['items']
    ack=c.request('/runs/'+parent['run']+'/receipt?verify=true');assert ack['readback_verified'] and ack['receipt_sha256']==parent['receipt']
    srcfiles={n:next(a['sha256'] for a in ack['artifacts'] if a['name']==n) for n in ('historical-native.npz','case_results.jsonl','questions.jsonl','conclusion.json','protocol.json')}
    for n,h in srcfiles.items():assert file_sha(src/n)==h
    save(OUT/'new-method-search.json',searches)
    qs=[q for q in B.rows(src/'questions.jsonl') if q['stage']=='historical'];assert len(qs)==78
    qp=OUT/'questions.jsonl';write_lines(qp,qs);sha=file_sha(qp);pp=B.read(src/'protocol.json');vers=code()
    sel=RULES|dict(parent=parent['run'],parent_receipt=parent['receipt'],source_files=srcfiles,versions=vers,choices=pp['analysis']['selection']['choices'],ids=pp['analysis']['selection']['ids'],history_sha=file_sha(OUT/'new-method-search.json'))
    plan=pp|dict(title='真实物体绿灰单元共同可达剂量：原生部分抑制与等幅职责比较',objective='把天然写入力相差两到三倍的绿灰单元减弱到同一可达剂量后，色别竞争和色词整体偏好各由谁推动？',principle=RULES['dose'],criteria=RULES['gate'],hypothesis='按同一剂量比较，共享组的相对优势偏向色词整体，独有组的相对优势偏向本色。',alternatives='同一组同时更强地影响两个读出，或只有其中一色通过。',
      dataset=pp['dataset']|dict(id='green-gray-39-reused-native-calibration',case_count=78,content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest([q['case_id'] for q in qs]),exposure=RULES['population']),
      acquisition=pp['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=sha,code_sha256=digest(vers),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),capture=pp['acquisition']['capture']|dict(boundary='Use existing archived native A/postattention/final residual; new per-arm raw partial suppression, realized dose and outputs. No new prompt forward.')),
      analysis=dict(method_version=METHOD,selection=sel,scoring_sha256=digest(RULES),code_sha256=digest(vers),required_artifact_roles=['questions','native_field','results','case_results']),entrypoint_sha256=file_sha(ENTRY))
    validate_plan(plan);save(OUT/'plan.json',plan);print(len(qs),digest(plan),flush=True)

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=B.rows(qp);pp=B.read(qp.parent/'protocol.json');s=pp['analysis']['selection'];rid=B.read(qp.parent/'review.json')['server_run_id']
    assert rid and digest(pp)==B.read(qp.parent/'preflight.json')['plan_sha256'] and s['versions']==code() and file_sha(qp)==pp['dataset']['content_sha256']
    src=Path(B.read(O.OUT/'closeout.json')['work']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),512*2**20,operation='相同可达剂量的原生投影')
    for n,h in s['source_files'].items():assert file_sha(src/n)==h
    prev={r['case_id']:r for r in B.rows(src/'case_results.jsonl')};pool=s['ids'];records=[];rawgamma=[];doses=[]
    with ZipFile(w/'source.zip','w',ZIP_DEFLATED) as z:
        for f in code():z.write(ROOT/f,f)
        z.write(OUT/'new-method-search.json','indexed-search.json')
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path='source.zip',role='script',retention='important')]))
    O.checked_model_snapshot();start=time.monotonic()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),np.load(src/'historical-native.npz') as data:
        m=Engine();t=m.t;choices=s['choices'];assert data['ids'].tolist()==[q['case_id'] for q in qs]
        try:
            with m.block(39) as layer:
                for j in range(0,len(qs),N.BATCH):
                    chunk=qs[j:j+N.BATCH];n=len(chunk);chunk=chunk+[chunk[-1]]*(N.BATCH-n)
                    ii=list(range(j,j+n))+[j+n-1]*(N.BATCH-n);rows=[prev[q['case_id']] for q in chunk];colors=[q['expected'] for q in chunk]
                    load=lambda k:t.from_numpy(data[k][ii].copy()).view(t.bfloat16).cuda()
                    a=t.zeros((N.BATCH,N.WIDTH,17408),device='cuda',dtype=t.bfloat16);a[:,-1]=load('a')
                    post,ref=load('post'),load('y');z=m.logits(ref);pb=z.float().softmax(-1);mask=t.zeros(z.shape[-1],dtype=t.bool,device='cuda');mask[sum(choices,[])]=True
                    coords={tag:[pool[tag]]*N.BATCH for tag in pool}
                    coords.update({tag+'/control':[r['control_units'][tag] for r in rows] for tag in pool})
                    ids={k:t.tensor(v,dtype=t.long,device='cuda') for k,v in coords.items()};batch=t.arange(N.BATCH,device='cuda')[:,None]
                    budget=t.tensor([.65*min(r['doses'][tag][k] for tag in pool for k in ('edit','control_raw')) for r in rows],device='cuda')
                    def project(index,gamma):
                        b=a.clone();b[batch,-1,index]=(a[batch,-1,index].float()*(1-gamma[:,None])).to(b.dtype);return post+layer.mlp.down_proj(b)[:,-1]
                    union=t.tensor([sorted(set(sum(pool.values(),[])))]*N.BATCH,device='cuda');rest=a.clone();old=rest[batch,-1,union].clone();rest[batch,-1,union]=0;rest[batch,-1,union]=old
                    native=post+layer.mlp.down_proj(a)[:,-1];rr=post+layer.mlp.down_proj(rest)[:,-1]
                    exact=(native==ref).all(-1)&(rr==ref).all(-1)&(m.logits(rr)==z).all(-1)
                    def met(y):return O.metrics(m,m.logits(y),choices,mask,colors,pb)
                    arm={'native':met(ref),'physical':met(rr)};arm_d={};coef={}
                    for name,idx in ids.items():
                        lo=t.zeros_like(budget);hi=t.ones_like(lo);best=ref.clone();err=budget.clone();chosen=lo.clone()
                        for step in range(10):
                            mid=(lo+hi)/2;y=project(idx,mid);actual=N.norm(y.float()-ref.float());dist=(actual-budget).abs();better=dist<err
                            best=t.where(better[:,None],y,best);chosen=t.where(better,mid,chosen);err=t.minimum(err,dist)
                            lo=t.where(actual<budget,mid,lo);hi=t.where(actual>=budget,mid,hi)
                        assert bool(((chosen>=0)&(chosen<=1)).all())
                        arm[name]=met(best);delta=best.float()-ref.float();arm_d[name]=N.norm(delta);coef[name]=chosen
                        if '/' not in name:
                            rot=(ref.float()+B.rotate(delta)).to(a.dtype);arm[name+'/rotate']=met(rot);arm_d[name+'/rotate']=N.norm(rot.float()-ref.float())
                    for i,q in enumerate(chunk[:n]):
                        all_d={k:float(v[i]) for k,v in arm_d.items()};all_c={k:float(v[i]) for k,v in coef.items()};d=float(budget[i]);stats={k:v[i] for k,v in arm.items()};parent=rows[i]
                        assert parent['top']==stats['native']['top'] and parent['arms']['native']['scores']==stats['native']['scores']
                        ok=bool(exact[i]) and d>=1 and all(.95<=v/d<=1.05 for v in all_d.values())
                        tg=q['expected']+'_only';ot='gray_only' if tg=='green_only' else 'green_only'
                        def effect(k,c,e):return stats[c][e]-stats[k][e]
                        contrasts={tag:effect(g,ctl,ep) for tag,g,ctl,ep in [
                          ('S-T-rotation','shared','shared/rotate','T'),('S-T-control','shared','shared/control','T'),('Own-D-rotation',tg,tg+'/rotate','D'),
                          ('Own-D-control',tg,tg+'/control','D'),('Own-D-opposite',tg,ot,'D')]}
                        contrasts['S-stronger-T']=contrasts['S-T-control']-effect(tg,tg+'/control','T')
                        contrasts['Own-stronger-D']=contrasts['Own-D-control']-effect('shared','shared/control','D')
                        records.append({k:parent[k] for k in ('case_id','family_id','family','expected','frame','stage','input','noun','top','output','correct','position','token','source_url')}|dict(run_id=rid,source_run_id=s['parent'],restored=bool(exact[i]),matched=ok,budget=d,coefficients=all_c,actual_doses=all_d,arms=stats,contrasts=contrasts,missing=None,counterexample=parent['counterexample'] or ('Some prespecified directional predictions failed' if min(contrasts.values())<=0 else None)))
                        rawgamma.append([all_c[k] for k in ids]);doses.append([all_d[k] for k in arm_d])
                    progress('B39 common attainable dose',min(j+N.BATCH,len(qs)),len(qs),start,m)
        finally:m.close()
    summary={};rng=np.random.default_rng(314102)
    for co in ('green','gray'):
        for frame in (0,1):
            rr=[r for r in records if r['expected']==co and r['frame']==frame];valid=[r for r in rr if r['matched']]
            for k in records[0]['contrasts']:
                x=np.array([r['contrasts'][k] for r in valid]);ci=np.quantile(x[rng.integers(len(x),size=(20000,len(x)))].mean(-1),[.005,.995]).tolist() if len(x) else None
                positive=float((x>0).mean()) if len(x) else None
                summary[f'{co}/{frame}/{k}']=dict(n=len(rr),valid=len(valid),mean=float(x.mean()) if len(x) else None,ci99=ci,positive_fraction=positive,passed=bool(ci and ci[0]>0 and positive>.5 and len(x)>=max(.8*len(rr),12)))
    with np.load(src/'historical-native.npz') as original:
        np.savez_compressed(w/'historical-native.npz',ids=[r['case_id'] for r in records],gamma=np.asarray(rawgamma),gamma_keys=list(ids),dose=np.asarray(doses),dose_keys=list(arm_d),a=original['a'])
    from real_object_color_overlap_view import build
    build(w,qs,records,pool)
    write_lines(w/'case_results.jsonl',records);save(w/'conclusion.json',dict(run_id=rid,state='completed',cases=len(records),matched=sum(r['matched'] for r in records),restored=sum(r['restored'] for r in records),source=s['parent'],contrasts=summary))
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='important') for n,role in [('historical-native.npz','native_field'),('source.zip','script'),('overlap-3d.html','derived')]]))
if __name__=='__main__':
    if sys.argv[1]=='freeze':setup(Path(sys.argv[2]))
    else:collect()
