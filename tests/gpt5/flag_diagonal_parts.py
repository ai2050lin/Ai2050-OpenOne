"""Test location-dependent flag-colour naming with verified, reusable native trials."""
from collections import Counter
from functools import partial
from io import BytesIO
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0] = [str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import flag_corner_qwen as F
from flag_corner_material import MAT, OUT, COLORS, colors, samples, ROOT, read, rows, save, write_lines, file_sha, digest, checked_dir, validate_plan, runtime_identity

D = OUT/'diagonal-parts'
ENTRY = ROOT/'tests/gpt5/flag_diagonal_parts.py'
METHOD = 'qwen14-dual-flag-opposite-corner.v1'
FRAGMENTS = [('very top corner touching the pole','very bottom corner farthest from the pole'),
             ('where the top edge starts at the hoist','where the bottom edge ends away from the hoist'),
             ('uppermost corner next to that staff','lowermost corner farthest from that staff'),
             ('top and pole-side edges','bottom and fly-side edges')]
RULE = dict(
    material='Use all 112 names and original geometric design-group splits from phase 3148. Public source already checked; two-corner model outputs not accessed for design. UCI data dictionary field 30 botright says bottom-left. Require both candidate bottom corners to consist solely of one identical opaque basic colour throughout the fixed 7x7 grid in the top-left parent sampling scheme mirrored horizontally/vertically. UCI historical value (gold=yellow) must agree. Eligibility cannot use model outputs. Retain all ineligible items, original field, both raw sample grids and reasons. Claims about these two corners on the versioned standardized drawings; strict panel excludes different colours across the bottom.',
    behavior='Use the unmodified parent upper prompts and results wherever already acquired. Change only the clause specifying corner in each prompt. No picture, options, labels or position code in input. Both stages retain original partition by entire design families, two original wording frames per stage and both colours, including identical-colour flags. Generate until EOS or 12 tokens; strict lowercase with case/whitespace/grey normalization. Compare actual complete words, not forced choices. Primary: within-item advantage of own corner over swapped-corner answers on true different-colour flags; jointly correct identification of actual parts.',
    gate='Each wording independently: at least 12 true distinct-corner flags across >=6 frozen design families and >=3 hues, >=6 same-colour controls; >=90% formatted answers, >=60% both corners correct among true discordants, >=70% both corners correct on true same-colour controls. On changed flags, mean accuracy across both corners beats each of opposite-corner answer, modal colour for each corner outside design family, nearest 5 other designs (exclude own), and the output of a different eligible name of closest design in the same wording by >.10; simultaneous minimum-gain 99% lower bound >0 resampling whole actual design families, seed 3161, 12000 draws. Register all per-case comparisons including if selected comparator gives the same answer. Confirmation opens only if discovery gate passes. Preserve previously sealed upper prompts and unexecuted lower prompts otherwise. At 12 independent pairs exact one-sided sign-test alpha .025 power ~.56 at .8 directional; grouping related designs reduces effective N. No population interpretation.',
    mechanism='Pre-existing B39 green 32 members and equal-count gray comparator are fixed; no universal colour head nominated. Do not open a neural intervention panel unless both behaviour stages pass. Retain full native B39 gate G, value U, product A and residuals at input-final position for actual generations. A head search/confirmation in new families conditional on success; collecting B39 does not establish the location-to-colour path. No new model inference on merely historical-colour ambiguity; same-parent free outputs and stable controls explicitly separated from independent model generalization.',
    resources='Qwen3-14B original BF16 local serial CUDA layer streaming, batch 8, preserve parent padded width if possible for repeatability, 3 GiB additional disk, bounded at 448 prompt opportunities (including reuse). Parent snapshot and tokenizer hashes inherited; report actual source SHA, tokenizer identity, timing and GPU progress.')

def versions():
    return F.versions() | {ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}

def audited_panel():
    meta=read(D/'historical-search.json');mat=meta['parents']['material']['files']
    for name,path in [('panel.jsonl',MAT/'panel.jsonl'),('designs.npz',MAT/'designs.npz'),('flagpedia-640.zip',OUT/'flagpedia-640.zip'),('uci-flags.zip',OUT/'uci-flags.zip')]:
        assert file_sha(path)==mat[name]
    data=[]
    with ZipFile(OUT/'flagpedia-640.zip') as images,ZipFile(OUT/'uci-flags.zip') as uci:
        desc=uci.read('flag.names').decode('ascii')
        assert 'botright Colour in the bottom-left corner' in desc
        for row in rows(MAT/'panel.jsonl'):
            im=np.asarray(Image.open(BytesIO(images.read(row['image']))).convert('RGBA'))
            h,w=im.shape[:2]; old=row['row'][29];old='yellow' if old=='gold' else old
            obj={k:row[k] for k in ['case_id','code','name','stage','split_group','corner','image']}
            obj.update(historical_bottom=old,missing=[])
            for key in ('left','right'):
                yx=[(h-1-y,x if key=='left' else w-1-x) for y,x in samples(np.linspace(0,.03,7),h,w)]
                rgba=np.stack([im[y,x] for y,x in yx]);labels=colors(rgba[:,:3].reshape(7,7,3)).ravel()
                col=COLORS[int(labels[0])] if np.all(labels==labels[0]) and np.all(rgba[:,3]==255) else None
                obj[key]=dict(colour=col,xy=[[x,y] for y,x in yx],rgba=rgba.tolist())
                if col is None:obj['missing'].append(key+' grid is mixed or transparent')
            if obj['left']['colour']!=obj['right']['colour']:obj['missing'].append('historical field left/right ambiguity affects this object')
            if obj['right']['colour']!=old:obj['missing'].append('historical field and lower right drawing differ')
            data.append(obj)
    return data

def freeze():
    from transformers import AutoTokenizer
    checked_dir(D,3*2**30,operation='双旗角冻结')
    history=read(D/'historical-search.json');assert history['hits'][0]['total']==0
    parent=read(OUT/'closeout-behavior.json');old=read(OUT/'plan.json')
    for n in ('case_results.jsonl','discovery-B39.npz','discovery-vocab.npz','questions.jsonl'):
        assert file_sha(ROOT/parent['work']/n)==history['parents']['behavior']['files'][n]
    tok=AutoTokenizer.from_pretrained(F.B.MODEL,local_files_only=True)
    panel=audited_panel();write_lines(D/'both-corners.jsonl',panel)
    eligible={r['code']:r for r in panel if not r['missing']}
    archive={r['case_id']:r for r in rows(ROOT/parent['work']/'case_results.jsonl')}
    qs=[]
    for r in rows(OUT/'questions.jsonl'):
        if r['code'] not in eligible:continue
        geo=eligible[r['code']]
        for part in ('upper','lower'):
            q=dict(r);parent_id=q['case_id'];q.update(parent_id=parent_id if part=='upper' else None,case_id=parent_id+'/'+part,which=part,reuse=part=='upper' and 'output' in archive[parent_id])
            if part=='lower':
                a,b=FRAGMENTS[r['frame_id']];assert q['prompt'].count(a)==1
                q['prompt']=q['prompt'].replace(a,b);q['part']='bottom right (lower fly end)';q['color']=q['expected']=geo['right']['colour']
                chat=tok.apply_chat_template([dict(role='user',content=q['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);q['actual_input']=chat;q['input_ids']=list(enc.input_ids)
                st=chat.index(q['noun'],chat.index(q['prompt']));end=st+len(q['noun'])
                q['entity_tokens']=[i for i,(x,y) in enumerate(enc.offset_mapping) if x<end and y>st]
            q.pop('controls',None);qs.append(q)
    write_lines(D/'questions.jsonl',qs);qsha=file_sha(D/'questions.jsonl')
    units=read(OUT.parent/'real_object_color_shared_units_v1/archived-group-members.json')
    s=dict(versions=versions(),rules=RULE,choices=old['analysis']['selection']['choices'],panel=file_sha(D/'both-corners.jsonl'),history=file_sha(D/'historical-search.json'),parent=parent,units=units,width=max(old['analysis']['selection']['width'],16*((max(len(q['input_ids']) for q in qs)+F.S.CAP+15)//16)),batch=8)
    h=file_sha(ENTRY)
    p=old|dict(title='同一面真实旗帜换问对角：物品身份与部位共同决定自由选色吗',objective='在相同实物、固定旗杆方向和一致的历史参照下，区别按身份及部位检索与对该旗笼统猜一个颜色。',hypothesis='仅改变所问角落，模型可以在异色的两个角各答对其色，并超过换角、换名和设计先验。',alternatives='总答常见色、熟悉国名、纹样近似、方位词偏好、错读历史列。',principle=RULE['behavior'],criteria=RULE['gate'],family_ids=['real-object-color','flag-corner-identity','within-object-two-parts'],entrypoint_sha256=h,
        dataset=old['dataset']|dict(id='uci-flagpedia-dual-diagonal-verified',content_sha256=qsha,questions_file_sha256=qsha,case_count=len(qs),split_manifest_sha256=s['panel'],exposure=RULE['material']+RULE['behavior']),
        acquisition=old['acquisition']|dict(questions_file_sha256=qsha,inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=h,code_sha256=digest(s['versions']),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy=True,max_new_tokens=F.S.CAP,thinking=False,batch=8,width=s['width']),capture=dict(layers=[39],readouts=['last prompt token'],boundary=RULE['mechanism'])),
        analysis=dict(method_version=METHOD,selection=s,code_sha256=digest(s['versions']),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(p);save(D/'plan.json',p)
    print('Flags',[(stage,Counter('same' if r['corner']==r['right']['colour'] else 'different' for r in eligible.values() if r['stage']==stage)) for stage in ('discovery','confirm')],flush=True)

def evaluate(records,panel):
    with np.load(MAT/'designs.npz') as z:
        keys=z['codes'].tolist();dist=z['distance'];index={c:i for i,c in enumerate(keys)}
    def closest(code,others):
        return sorted(others,key=lambda x:(dist[index[code],index[x]],x))
    def modal(codes,part):
        counts=Counter(panel[c]['corner'] if part=='upper' else panel[c]['right']['colour'] for c in codes)
        return sorted(counts,key=lambda c:(-counts[c],c))[0]
    outputs=[];details=[]
    for f in (0,1):
        rr={(r['code'],r['which']):r for r in records if r['frame']==f}
        codes=sorted({k[0] for k in rr});cases=[]
        for c in codes:
            obj=panel[c];pair=[rr[c,p] for p in ('upper','lower')];ref=[r['expected'] for r in pair];words=[r['word'] for r in pair]
            pool=[k for k,v in panel.items() if v['split_group']!=obj['split_group']]
            near=closest(c,[k for k in panel if k!=c])[:5]
            peer=closest(c,[k for k in codes if k!=c])[0];parts=['upper','lower']
            ctrls=dict(swap_part=words[::-1],part_mode=[modal(pool,p) for p in parts],design=[modal(near,p) for p in parts],swap_name=[rr[peer,p]['word'] for p in parts])
            hit=lambda vals:sum(a==b for a,b in zip(vals,ref))/2
            cases.append(dict(code=c,frame=f,group=obj['split_group'],expected=ref,answers=words,changed=ref[0]!=ref[1],both=words==ref,hit=hit(words),proportion_formatted=sum(w in COLORS for w in words)/2,swap_name=peer,controls=ctrls,gains={k:hit(words)-hit(v) for k,v in ctrls.items()}))
        changed=[c for c in cases if c['changed']];same=[c for c in cases if not c['changed']];gs=sorted({c['group'] for c in changed});cols=list(cases[0]['gains'])
        if changed:
            sim=np.random.default_rng(3161).integers(len(gs),size=(12000,len(gs)))
            sizes=np.array([sum(c['group']==g for c in changed) for g in gs])
            sums=np.asarray([[sum(c['gains'][k] for c in changed if c['group']==g) for k in cols] for g in gs])
            ci=np.quantile((sums[sim].sum(1)/sizes[sim].sum(1)[:,None]).min(1),[.005,.995]).tolist()
        else:ci=None
        gains={k:float(np.mean([c['gains'][k] for c in changed])) if changed else None for k in cols}
        d=sum(c['both'] for c in changed);n=len(changed);st=sum(c['both'] for c in same);fmt=sum(c['proportion_formatted'] for c in cases)/len(cases)
        criteria=dict(capacity=n>=12 and len(gs)>=6 and len({v for c in changed for v in c['expected']})>=3 and len(same)>=6,format=fmt>=.90,distinct=n>0 and d>=.60*n,stable=len(same)>0 and st>=.7*len(same),baselines=ci is not None and min(gains.values())>.10 and ci[0]>0)
        outputs.append(dict(frame=f,flags=len(codes),changed=n,groups=len(gs),both_different=d,same=len(same),both_same=st,formatted=fmt,by_corner=[sum(r['answers'][i]==r['expected'][i] for r in cases) for i in range(2)],gains=gains,ci99=ci,criteria=criteria,passed=all(criteria.values())));details+=cases
    return dict(frames=outputs,passed=all(i['passed'] for i in outputs)),details

def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='旗面换角自然生成')
    p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp)
    assert s['versions']==versions() and digest(p)==read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(qp)==p['dataset']['content_sha256'] and s['panel']==file_sha(D/'both-corners.jsonl') and s['history']==file_sha(D/'historical-search.json')
    F.P.checked_model_snapshot();parent=ROOT/s['parent']['work'];archive={r['case_id']:r for r in rows(parent/'case_results.jsonl')};qmap={q['case_id']:q for q in qs}
    panel={r['code']:r for r in rows(D/'both-corners.jsonl') if not r['missing']}
    rec=[];details=[];art={'sources.zip':'reproducibility','both-corners.jsonl':'evidence','historical-search.json':'reproducibility'}
    import shutil
    for n in ('both-corners.jsonl','historical-search.json'):shutil.copyfile(D/n,w/n)
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in s['versions']:z.write(ROOT/n,n)
    rep=dict(run=read(qp.parent/'review.json')['server_run_id'],gates={},state='running',missing_head='No new source-head field or intervention in the paired behaviour study.')
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',rep);save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=k,retention='important') for n,k in art.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(F.S,'WIDTH',s['width']),patch.object(F.S,'BATCH',s['batch']):
        m=Engine()
        try:
            for stage in ('discovery','confirm'):
                if stage=='confirm' and not rep['gates']['discovery']['passed']:break
                group=[q for q in qs if q['stage']==stage];fresh=[q for q in group if not q['reuse']]
                current=[dict(archive[q['parent_id']],case_id=q['case_id'],raw_run=s['parent']['run'],raw_id=q['parent_id'],raw_file='discovery-B39.npz',reused=True) for q in group if q['reuse']]
                for i in range(0,len(fresh),96):
                    batch=[q|dict(cohort=stage+'-'+str(i)) for q in fresh[i:i+96]];native,rr,n=F.S.strict_generate(m,batch,s,w)
                    art[n]='native_field'
                    for ch in native:
                        logits=m.logits(ch['y'].cuda())[:len(ch['rows'])];ids=logits.argmax(-1).tolist()
                        for q,num in zip(ch['rows'],ids):assert next(v for v in rr if v['case_id']==q['case_id'])['first_token_id']==num
                    for r in rr:r.update(raw_run=rep['run'],raw_id=r['case_id'],raw_file=n,reused=False)
                    current.extend(rr)
                for r in current:
                    q=qmap[r['case_id']];word=r['output'].strip().casefold() if r['eos'] else None
                    r.update(stage=stage,word='gray' if word=='grey' else word,which=q['which'],code=q['code'],entity_tokens=q['entity_tokens'])
                    r['correct']=r['word']==r['expected']
                rec+=current;rep['gates'][stage],ds=evaluate(current,panel);details+=ds;flush()
        finally:m.close()
    seen={r['case_id'] for r in rec}
    for q in qs:
        if q['case_id'] not in seen:rec.append({k:q[k] for k in ('case_id','stage','which','code','frame','expected','noun','family_id')}|dict(missing='发现组未通过双旗角行为门，确认组未运行。'))
    rep.update(state='completed',prepared=len(qs),observed=len(seen),reused=sum(r.get('reused',False) for r in rec),unopened=len(qs)-len(seen));rep['new_model_inputs']=len(seen)-rep['reused']
    save(w/'paired-scores.json',details);art['paired-scores.json']='results';flush()

if __name__=='__main__':
    {'freeze':freeze,'collect':collect}[sys.argv[1]]()
