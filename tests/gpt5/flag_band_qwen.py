"""Compare unguided whole-sequence and single-position naming on verified real stripes."""
from collections import Counter
from functools import partial
import math,os,re,sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(ROOT),str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5')]
import flag_corner_qwen as F
from flag_band_sources import D as MATERIAL, MAT,OUT, COLORS,colors,near_distance,read,rows,save,write_lines,digest,file_sha,validate_plan,checked_dir
from deploy.test_archive_client import runtime_identity

D=MATERIAL/'model';ENTRY=ROOT/'tests/gpt5/flag_band_qwen.py';METHOD='qwen14-flag-bands-order-index.v1'
RULE=dict(material='Use exact textual and pixel-verified parent items. All old measured names and their geometric relatives are discovery/calibration only. Recheck every reserve candidate against every previously measured full parent design (32x32, <=.04 Hungarian colour-permutation distance) and exclude its whole family if exposed by this check. Reserve family membership is unchanged. Freeze two disjoint slices of reserve before model outcomes. Select a stable balanced partition on physical geometry only, >=12 items/6 groups per slice; rank by weak-side object count, nonpalindromic count, family count balance, deterministic seed. If infeasible, retain the exploratory calibration and preserve reserve. No reuse of original unopened corner questions.',
    prompts='Two wordings per object. Name, count, physical orientation, plain underlying main bands supplied; neither target colours, options, diagrams nor a labelled example. Complete base sequence both forward and reverse, and a separate question for each single physical position. Report unordered MULTISET incl multiplicity, full sequence, bidirectional correctness and all single positions; exclude palindromes from directed order tests only. List format comma-separated basic words + EOS within 12 tokens, no stripping punctuation, permit grey=gray. Note that this is an ordered request whose output is rescored for inventory, not a separate unconstrained recall task.',
    gates='Calibration: >=8 items/4 actual sequences, >=80% parseable full lists and >=85% valid single responses in each wording; establishes measurement only. Then independently frozen reserve A sampled. For either confirmation panel and each wording separately require >=12 individuals, >=6 disjoint design groups, >=6 non-palindromic items; format >=80% lists and >=85% singles. Inventory route: at least .70 list multiset hit and >.10 margin over both own size/axis modal sequence and same-stage swapped comparable object, lower 99% simultaneous bootstrap of minimum difference >0. Order route: inventory+ >=.60 nonpalindromic objects BOTH canonical and reverse exactly correct, canonical/reverse list mean exact beats true-inventory random permutation chance and reversed answer by >.10, both joint lower99 >0. Single binding: >=.60 all single positions correct plus mean individual hits >.10 over within-object colour-multiset chance, same-position matched other-name outputs and held-family-excluded axis/number modal sequence, lower99>0. Dissociation: inventory route + >=.25 fraction of objects with both directional lists exactly correct yet at least one wrong single, net over opposite dissociation >.15 with lower99>0. Open reserve B only if one route passes both wordings on A; confirm SAME routes only. Equal object weights; 12000 shared whole-family bootstrap draws seed 3164. Insufficient matched peer: flag and use subset only when >=80% coverage and at least 6 families. Report all gains, sample counts and power limitations. If A inadequate, conclusions remain exploratory; no neural interventions. At n=12 independent directional observations one-sided .025 sign-test power is about .56 at true direction rate .8; repeated frames do not double N.',
    controls='Orientation/count only baseline without name: for each target select modal true canonical sequence for objects of same orientation/count outside the entire design family, fallback same count then undefined. Same-stage wrong identity: same axis and number of bands, other object (prefer own geometry family then deterministic identity hash); no selection by output or true order. Uniform permutation conditional on actual multiset has exact-order probability product factorial(multiplicity)/factorial(N) and expected single-location hit sum (multiplicity/N)^2. Also score reversing a list unchanged for the opposite request. True-multiset oracle supplies no evidence of unaided factual recall.',
    native='Original local Qwen3-14B BF16, CUDA single worker, batch 8, full raw B39 G/U/A/post and final residual at first prediction position; at every actually generated token (including delimiters/EOS) retain native G/U/A of the 52 published union members of green/gray groups, preceding input token and first/each next emitted ID. 3 GiB incremental disk reserve, serial geometry, 12 token maximum. Comparing values does not prove causality. New source head, unexpected neural claims or steering require separately registered unseen families and actual matched controls.')
def versions():return F.versions()|{f'tests/gpt5/{n}':file_sha(ROOT/'tests/gpt5'/n) for n in ('flag_band_sources.py','flag_band_qwen.py')}

def held_shapes(data):
    from io import BytesIO
    from PIL import Image
    seen=set()
    for ack in (read(OUT/'closeout-behavior.json'),read(OUT/'diagonal-parts/model/closeout.json')):
        seen.update(r['code'] for r in rows(ROOT/ack['work']/'case_results.jsonl') if 'output' in r)
    with np.load(MAT/'designs.npz') as z:
        prior=[g for code,g in zip(z['codes'].tolist(),z['grids']) if code in seen]
    assert len(prior)==len(seen)
    bad=set()
    with ZipFile(OUT/'flagpedia-640.zip') as z:
        for r in data:
            if r['stage']!='reserve':continue
            a=np.asarray(Image.open(BytesIO(z.read(r['image']))).convert('RGBA'));h,w=a.shape[:2];sub=a[np.ix_(((np.arange(32)+.5)*h/32).astype(int),((np.arange(32)+.5)*w/32).astype(int))]
            grid=colors(sub[:,:,:3]);grid[sub[:,:,3]<128]=len(COLORS)
            if any(near_distance(grid,previous)<=.04 for previous in prior):bad.add(r['family'])
    return bad

def allocation(rs):
    held=[r for r in rs if r['stage']=='reserve'];gs=sorted({r['family'] for r in held});best=None
    if len(gs)>=12:
        for seed in range(1024):
            order=sorted(gs,key=lambda g:digest([3164,seed,g]))
            gs_a=set(order[:len(order)//2]);sides=[[r for r in held if (r['family'] in gs_a)==k] for k in (True,False)]
            nn=min(map(len,sides));npal=min(sum(r['reference']['seq']!=r['reference']['seq'][::-1] for r in side) for side in sides)
            if nn<12 or npal<6:continue
            val=(nn,npal,-seed)
            if best is None or val>best[0]:best=(val,gs_a)
    return {g:('A' if g in best[1] else 'B') if best else 'unopened' for g in gs}

def prompt(r,task,frame):
    ref=r['reference'];seq=ref['seq'];n=len(seq);side=['top','bottom'] if ref['axis']=='horizontal' else ['left','right']
    base=(f"An atlas shows the flag of {r['name']} from the front, hoist on the left. It has {n} main {ref['axis']} bands. Consider only the bands underneath any emblem." if frame==0 else
          f"Picture a front view of the flag of {r['name']}, with the staff on the left. A catalogue describes its {n} main {ref['axis']} stripes, ignoring any design printed over them.")
    if task in ('forward','reverse'):
        start,end=side if task=='forward' else side[::-1]
        question=(f"Starting at the {start} and moving to the {end}, give the colors in order." if frame==0 else f"Read from the {start} toward the {end}. What is the sequence of stripe colors?")
        return base+' '+question+'\nReply with the lowercase English basic color of each band, separated by commas, including repeated colors. Give no other text.',','.join(seq if task=='forward' else seq[::-1])
    i=int(task);name=[side[0],side[1]][i] if n==2 else [side[0],'middle',side[1]][i]
    question=(f"What basic color is the {name} band?" if frame==0 else f"Which basic color belongs to the {name} stripe?")
    return base+' '+question+'\nReply with one lowercase English basic color word only, without punctuation.',seq[i]

def freeze():
    from transformers import AutoTokenizer
    checked_dir(D,3*2**30,operation='冻结完整色序和逐位问法')
    ack=read(MATERIAL/'closeout.json');h0=read(MATERIAL/'readback.json')
    assert not ack['missing'] and file_sha(MATERIAL/'case_results.jsonl')==h0['case_results.jsonl']
    data=[r for r in rows(MATERIAL/'case_results.jsonl') if not r['missing']];bad=held_shapes(data);panel=[r for r in data if r['stage']=='discovery' or r['family'] not in bad];split=allocation(panel)
    tok=AutoTokenizer.from_pretrained(F.B.MODEL,local_files_only=True);qs=[]
    for r in panel:
        st='calibration' if r['stage']=='discovery' else split[r['family']]
        for fr in (0,1):
            for task in ['forward','reverse']+[str(i) for i in range(len(r['reference']['seq']))]:
                txt,expected=prompt(r,task,fr);chat=tok.apply_chat_template([dict(role='user',content=txt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);p=chat.index(r['name'],chat.index(txt));end=p+len(r['name'])
                owner=[i for i,(x,y) in enumerate(enc.offset_mapping) if x<end and p<y];assert owner
                qs.append(dict(case_id=f"{st}/{r['case_id']}/{fr}/{task}",code=r['case_id'],noun=r['name'],part='main stripe(s)',source='name and geometry only',card=None,frame=fr,stage=st,cohort=st,task=task,seq=r['reference']['seq'],axis=r['reference']['axis'],family_id=r['family'],position='final prompt and subsequent greedy steps',prompt=txt,actual_input=chat,input_ids=list(enc.input_ids),owner_tokens=owner,color=expected,expected=expected))
    write_lines(D/'questions.jsonl',qs);h=file_sha(D/'questions.jsonl');vv=versions()
    u=read(OUT.parent/'real_object_color_shared_units_v1/archived-group-members.json')['group_ids'];units=sorted({x for v in u.values() for x in v});assert len(units)==52
    old=read(OUT/'diagonal-parts/model/plan.json');width=16*((max(len(q['input_ids']) for q in qs)+F.S.CAP+15)//16)
    cfg=dict(rules=RULE,versions=vv,parent=ack,split=split,excluded=sorted(bad),units=units,choices=old['analysis']['selection']['choices'],width=width,batch=8,material=file_sha(MATERIAL/'case_results.jsonl'))
    eh=file_sha(ENTRY);p=old|dict(title='同一真实旗的双向色序与各位置：能说出颜色、能排序、能按部位取词吗',
      objective='在不提供颜色的条件下区分已知旗名所引起的颜色多重集、可逆顺序与单位置绑定。',principle=RULE['prompts'],hypothesis='列举到正确组成色与完整逆序和单位置准确性在若干物品上可以分离。',alternatives=RULE['controls'],criteria=RULE['gates'],family_ids=['real-object-color','flag-corner-identity','band-order-position'],entrypoint_sha256=eh,
      dataset=old['dataset']|dict(id='dual-source-real-flag-bands',content_sha256=h,questions_file_sha256=h,case_count=len(qs),split_manifest_sha256=digest([(q['case_id'],q['family_id']) for q in qs]),exposure=RULE['material']),
      acquisition=old['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,entrypoint_sha256=eh,code_sha256=digest(vv),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy=True,max_new_tokens=F.S.CAP,width=width,batch=8,thinking=False),capture=dict(layers=[39],readouts=['last prompt','each actual generated step'],boundary=RULE['native'])),
      analysis=old['analysis']|dict(method_version=METHOD,selection=cfg,code_sha256=digest(vv),scoring_sha256=digest(RULE)))
    validate_plan(p);save(D/'plan.json',p);print(Counter(q['stage'] for q in qs),split,'excluded',bad,flush=True)

def decoded(text,eos):
    if not eos:return []
    words=[w.strip().lower() for w in text.split(',')];words=['gray' if w=='grey' else w for w in words]
    return words if all(w in COLORS for w in words) else []

def statistics(rr,allq):
    rs=[];frames=[]
    for fr in (0,1):
        indexed={(r['code'],r['task']):r for r in rr if r['frame']==fr}
        objects={r['code']:r for r in allq if r['frame']==fr and r['task']=='forward'}
        codes=sorted({c for c,_ in indexed})
        for c in codes:
            q=objects[c];seq=q['seq'];n=len(seq)
            fw=indexed[c,'forward']['words'];bw=indexed[c,'reverse']['words']
            singles=[indexed[c,str(i)]['words'] for i in range(n)];pos=[w[0] if len(w)==1 else None for w in singles]
            pool=[v for v in objects.values() if v['family_id']!=q['family_id'] and len(v['seq'])==n]
            pool=[v for v in pool if v['axis']==q['axis']] or pool
            fq=Counter(tuple(v['seq']) for v in pool);mode=list(min(fq,key=lambda s:(-fq[s],s))) if fq else None
            peers=[k for k in codes if k!=c and objects[k]['axis']==q['axis'] and len(objects[k]['seq'])==n]
            peer=min(peers,key=lambda k:(objects[k]['family_id']!=q['family_id'],digest([3164,c,k]))) if peers else None
            lists=[fw,bw];targets=[seq,seq[::-1]];valid=sum(len(l)==n for l in lists)/2
            inv=lambda w:Counter(w)==Counter(seq)
            inventory=sum(inv(w) for w in lists)/2;exact=sum(w==y for w,y in zip(lists,targets))/2
            chance=math.prod(math.factorial(v) for v in Counter(seq).values())/math.factorial(n)
            poshit=lambda a:sum(x==y for x,y in zip(a,seq))/n
            peer_lists=[indexed[peer,t]['words'] for t in ('forward','reverse')] if peer else None
            peer_s=[indexed[peer,str(i)]['words'] for i in range(n)] if peer else None
            correct_single=poshit(pos);both=fw==seq and bw==seq[::-1];all_single=pos==seq
            rs.append(dict(code=c,frame=fr,family=q['family_id'],stage=q['stage'],seq=seq,forward=fw,reverse=bw,singles=pos,nonpal=seq!=seq[::-1],list_fmt=valid,single_fmt=sum(w is not None for w in pos)/n,inventory=inventory,list_exact=exact,both=both,single_accuracy=correct_single,all_single=all_single,mode=mode,peer=peer,
                ordered_fail_single=both and not all_single,opposite=all_single and not both,
                gains=dict(inventory_mode=inventory-float(inv(mode)) if mode else None,inventory_name=inventory-sum(inv(w) for w in peer_lists)/2 if peer else None,
                order_chance=exact-chance,order_swap=exact-sum(w==y for w,y in zip(lists,targets[::-1]))/2,single_chance=correct_single-sum((v/n)**2 for v in Counter(seq).values()),
                single_mode=correct_single-poshit(mode) if mode else None,single_name=correct_single-poshit([v[0] if len(v)==1 else None for v in peer_s]) if peer else None,
                diss=float(both and not all_single)-float(all_single and not both))))
        gf=[r for r in rs if r['frame']==fr];npal=[r for r in gf if r['nonpal']];avg=lambda pool,key:sum(r[key] for r in pool)/len(pool) if pool else None
        families=len({r['family'] for r in gf})
        def compare(pool,names):
            eligible=[r for r in pool if all(r['gains'][k] is not None for k in names)];groups=sorted({r['family'] for r in eligible})
            if not eligible:return dict(n=0,groups=0,gains={},interval=None,passed=False)
            sums=np.array([[sum(r['gains'][k] for r in eligible if r['family']==g) for k in names] for g in groups]);ns=np.array([sum(r['family']==g for r in eligible) for g in groups]);dr=np.random.default_rng(3164).integers(len(ns),size=(12000,len(ns)));a=sums.sum(0)/ns.sum();ci=np.quantile((sums[dr].sum(1)/ns[dr].sum(1)[:,None]).min(1),[.005,.995]).tolist()
            passed=len(eligible)>=.8*len(pool) and len(groups)>=6 and float(a.min())>(.15 if names==['diss'] else .1) and ci[0]>0
            return dict(n=len(eligible),groups=len(groups),gains=dict(zip(names,a.tolist())),interval=ci,passed=passed)
        comp=dict(inventory=compare(gf,['inventory_mode','inventory_name']),order=compare(npal,['order_chance','order_swap']),position=compare(gf,['single_chance','single_mode','single_name']),dissociation=compare(gf,['diss']))
        fmt=avg(gf,'list_fmt')>=.8 and avg(gf,'single_fmt')>=.85;ready=fmt and len(gf)>=12 and families>=6 and len(npal)>=6
        inv=bool(ready and avg(gf,'inventory')>=.70 and comp['inventory']['passed'])
        routes=dict(inventory=inv,order=bool(inv and avg(npal,'both')>=.60 and comp['order']['passed']),position=bool(ready and avg(gf,'all_single')>=.60 and comp['position']['passed']),dissociation=bool(inv and avg(gf,'ordered_fail_single')>=.25 and comp['dissociation']['passed']))
        frames.append(dict(frame=fr,n=len(gf),groups=families,nonpal=len(npal),format_pass=fmt,list_format=avg(gf,'list_fmt'),single_format=avg(gf,'single_fmt'),inventory=avg(gf,'inventory'),both_order=sum(r['both'] for r in gf),both_nonpal=sum(r['both'] for r in npal),all_single=sum(r['all_single'] for r in gf),single_accuracy=avg(gf,'single_accuracy'),ordered_fail_single=sum(r['ordered_fail_single'] for r in gf),both_and_all=sum(r['both'] and r['all_single'] for r in gf),comparisons=comp,routes=routes))
    return dict(frames=frames,format_pass=all(r['format_pass'] for r in frames),passed=[k for k in frames[0]['routes'] if all(r['routes'][k] for r in frames)]),rs

def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='无标签旗面顺序与生成原场')
    p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp);qm={q['case_id']:q for q in qs}
    assert s['versions']==versions() and file_sha(qp)==p['dataset']['content_sha256'] and digest(p)==read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(MATERIAL/'case_results.jsonl')==s['material']
    rep=dict(run=read(qp.parent/'review.json')['server_run_id'],state='running',gates={});rec=[];pairs=[];art={'sources.zip':'reproducibility'}
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',rep);save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=k,retention='important') for n,k in art.items()]))
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in s['versions']:z.write(ROOT/n,n)
        for n in ('history.json','conclusion.json','closeout.json'):z.write(MATERIAL/n,'sources/'+n)
    flush();print('Validating registered model snapshot before single CUDA lease',flush=True);F.P.checked_model_snapshot()
    orig=F.S.forward
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(F.S,'WIDTH',s['width']),patch.object(F.S,'BATCH',8):
        m=Engine()
        try:
            for st in ('calibration','A','B'):
                group=[q for q in qs if q['stage']==st]
                if not group or (st=='A' and not rep['gates']['calibration']['format_pass']) or (st=='B' and not rep['gates'].get('A',{}).get('passed')):break
                # Batch across tasks; at later decode steps only still-active list prompts run.
                for i in range(0,len(group),128):
                    key=st+'-'+str(i);batch=[q|dict(cohort=key) for q in group[i:i+128]];ids=[];steps=[];vals=[]
                    def capture(engine,active,generated,first):
                        chunks=orig(engine,active,generated,True)
                        for chunk in chunks:
                            n=len(chunk['rows']);vals.append(torch.stack([chunk[k][:n,s['units']] for k in ('g','u','a')],1).contiguous().view(torch.uint16).numpy())
                            for q in chunk['rows']:ids.append(q['case_id']);steps.append(len(generated[q['case_id']]))
                        return chunks
                    with patch.object(F.S,'forward',capture):native,outs,full=F.S.strict_generate(m,batch,s,w)
                    del native
                    f=key+'-steps.npz';np.savez_compressed(w/f,ids=ids,step=steps,values=np.concatenate(vals));art[full]=art[f]='native_field'
                    for r in outs:
                        q=qm[r['case_id']];r.update({k:q[k] for k in ('code','task','seq','axis','stage')})
                        r['words']=decoded(r['output'],r['eos']);r['correct']=r['words']==q['expected'].split(',');r['counterexample']=None if r['correct'] else 'Different order, word or format; see full original text and EOS.'
                        r['full_field']=full;r['steps_file']=f
                    rec.extend(outs);flush()
                rep['gates'][st],ss=statistics([r for r in rec if r['stage']==st],qs);pairs+=ss;flush()
        finally:m.close()
    seen={r['case_id'] for r in rec}
    rec.extend({k:q[k] for k in ('case_id','code','task','frame','stage','expected','family_id')}|dict(missing='预注册的前序行为或独立组容量未过门，未运行。') for q in qs if q['case_id'] not in seen)
    rep.update(state='completed',prepared=len(qs),measured=len(seen),unopened=len(qs)-len(seen),confirmed=sorted(set(rep['gates'].get('A',{}).get('passed',[]))&set(rep['gates'].get('B',{}).get('passed',[]))))
    save(w/'paired-scores.json',pairs);art['paired-scores.json']='results';flush()
if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()
