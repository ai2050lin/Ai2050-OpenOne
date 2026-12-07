"""Locate a directly readable red–white contrast in matched names; retain genuine word choices."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

import free_alias_b39_gate_value as base
import plant_organ_colour_layers as layers
from green_source_shape_technical import (CENTER, MDL, TOKEN_FILE, Center, Client, GpuLease,
    assert_closed, bounded_engine, checked_dir, digest, file_sha, read, save, snapshot, validate_plan, write_questions)
from white_source_shape_field_preflight import lines


HERE=layers.HERE
OUT=HERE/'result/free_red_white_alias_onset_v1'
SRC=base.organ.SRC
ORIGINAL=HERE/'result/routine-work/run-i7rzr_zw'
EXTRA=base.prior.EXTRA
SCRIPT=HERE/'free_red_white_alias_onset.py'
HTML=HERE/'free_red_white_alias_onset.html'
METHOD='free-red-white-alias-onset.v1'
SITES=['before_name','name_end','before_organ','organ','answer']
BUDGET=180
RULE=dict(
    acquisition='Eight previously answered Nandina flower/fruit prompts, common and Latin names, two frames. Two name-frame combinations previously lacked full trajectories; previously sampled cases lack name-end and before-name sites. Record embedding and 40 native block outputs at five genuine prefilling sites and final full-vocabulary first token. Reuse recorded continuations verbatim. One BF16 CUDA batch width 208, one serial forward, hard 180 seconds including process startup. No intervention or new-behaviour claim.',
    calibration='Tokenizer and material identity; before-name bit-level equality across alias arm in each paired prompt; exactly the same vectors for both organs through before-organ at every boundary; exact equality on all earlier overlapping sites for previously sampled Nandina rows; unrestricted first token identical to archived free response on all eight. In supplemental old archive match prompt, positions and generated IDs to prior parsed panel. Refuse scientific scoring if mandatory checks fail.',
    primary='Fixed red=1151, white=5782. At each boundary h report (unembed_red-unembed_white)*final_norm_gamma dot h divided by sqrt(mean(h^2)+eps). This shared final lens measures the red/white preference and can give the wrong whole-vocabulary word. Delta=common-minus-Latin, contrast within same wording and organ. For Nandina report first three consecutive boundaries with delta >=0.50, and first lasting to the end with common>=.25 and Latin<=-.25 at that site. No retrospective tuned layers. Also report each arm and separate postattention B39 at answer.',
    prediction='For 48 previously observed, discovery-disjoint extra genera separately per organ/frame, remove either alias with explicit or previously flagged colour cues. Use all directions of final red-white alias change. In rows with abs(final delta)>=.5, use sign of hs[32] at answer to predict its sign (ties half). Require >=12 genera, 3+ each direction, >=.75 accuracy and >=.10 gain vs majority sign fitted on old discovery cohort within organ/frame, with corrected one-sided paired sign p*4<=.05 in all four panels. Use exact unchanged embedding of last prompt token as negative control. Record changed and unchanged actual words, also frequency of actual bidirectional red/white swaps; no held family selection by predicted values. Current 48 are independent of discovery but previously opened. A generic margin shift need not switch words.',
    scope='No true typical-colour label inferred from documentary colours. A first readable contrast is not the origin of stored information. No new held family intervention, sealed data or release. Supplemental trajectories lack pre-name/site and the attention-to-MLP boundary. Keep missing views explicit.')


def location(q, tok):
    e=tok.encode(q['actual_input'],add_special_tokens=False)
    assert e.ids==q['input_ids']
    def span(prefix,word):
        text=q['actual_input'];assert text.count(prefix+word+'.')==1
        i=text.index(prefix+word+'.')+len(prefix)
        return [j for j,(a,b) in enumerate(e.offsets) if a<i+len(word) and b>i]
    n=span('\nPlant: ',q['display']);p=span('\nOrgan: ',q['part'])
    assert len(p)==1 and n[0]>0 and n[-1]<p[0]
    return [n[0]-1,n[-1],p[0]-1,p[0],len(e.ids)-1]


def launch():
    checked_dir(OUT,256*2**20,operation='南天竹缺位原场补采与跨属复用')
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    assert not (OUT/'run-location.json').exists()
    assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not cli.request('/runs?method='+METHOD+'&limit=1')['total']
    inputs={};weights=[Path(base.organ.__file__),HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py',HTML,SCRIPT]
    for root,names in ((SRC,['questions.jsonl','protocol.json','case_results.jsonl','discovery-B39.npz','held-B39.npz']),
                      (ORIGINAL,['questions.jsonl']+[p.name for p in sorted(ORIGINAL.glob('fields-*.npz'))]),
                      (EXTRA,['questions.jsonl','case_results.jsonl']+[p.name for p in sorted(EXTRA.glob('fields-*.npz'))]),
                      (base.prior.OUT,['questions.jsonl']), (base.OUT,['conclusion.json','case_results.jsonl'])):
        inputs[root.name]=base.parent(cli,root,names)
    assert len(list(EXTRA.glob('fields-*.npz')))==49 and len(list(ORIGINAL.glob('fields-*.npz')))==22
    old=read(SRC/'protocol.json');acq=old['acquisition']
    assert snapshot(MDL)==acq['model_snapshot'] and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    assert [tok.encode(v,add_special_tokens=False).ids for v in ('red','white')]==[[1151],[5782]]
    qs=[q for q in lines(SRC/'questions.jsonl') if q['task']=='colour' and q['noun']=='Nandina domestica']
    assert len(qs)==8
    for q in qs:q['sites']=location(q,tok)
    write_questions(OUT/'questions.jsonl',qs)
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(SCRIPT)
    proposal=dict(review='approved',authority='User authorised automated routine bounded research on open material. No participation-layer proposal or sealed data.',
                  gpu_seconds=BUDGET,private=True,rules=RULE,inputs=inputs,files={p.name:file_sha(p) for p in weights},search=file_sha(OUT/'centre-search.json'))
    save(OUT/'proposal.json',proposal)
    plan=old|dict(title='南天竹换名后的红白偏好何时可读及跨属预测',objective=RULE['primary'],principle=RULE['primary'],
       hypothesis='The higher common-name red/white margin appears by the middle-to-late answer representation and its direction generalizes across genera.',
       alternatives='Name token identity, organ or wording prior, nonpersistent projection, or late red/white changes that never switch the free word.',
       criteria=RULE['calibration']+' '+RULE['prediction'],
       dataset=old['dataset']|dict(id='open-nandina-eight-alias-questions',case_count=8,questions_file_sha256=sha,content_sha256=sha,
          split_manifest_sha256=digest([q['case_id'] for q in qs]),exposure='All eight items previously opened; supplemental CPU only on previously opened 48 other genera.'),
       acquisition=acq|dict(code_sha256=code,entrypoint_sha256=code,questions_file_sha256=sha,environment_sha256=digest(layers.runtime_identity()),
          inputs_sha256=digest([q['input_ids'] for q in qs]),generation=dict(script_args=['worker'],greedy_steps=1,batch=8,width=208),
          capture=dict(layers=list(range(41)),readouts=SITES,boundary='BF16 embedding and each block output, plus pre-MLP B39 answer and native first ID')),
       analysis=dict(method_version=METHOD,selection=proposal,code_sha256=code,scoring_sha256=digest(RULE),
                     required_artifact_roles=['questions','case_results','results','native_field','reproducibility','log']),
       entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan);save(OUT/'preflight.json',cli.preflight(plan))
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=.75,
        archive_decision='new_acquisition',archive_reason='已存南天竹四格中只有两格有全层轨迹，所有格都缺物名原位；48属其他题直接复用原场。',
        archive_source_run_id='',center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return layers.routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def capture(work,qs):
    from time import monotonic
    start=monotonic()
    import torch as t
    sys.path.insert(0,str(HERE.parent/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    if not t.cuda.is_available() or not t.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA unavailable')
    with GpuLease(),t.inference_mode():
        m=bounded_engine(Engine)()
        try:
            ids=t.full((8,208),m.tok.pad_token_id,dtype=t.long,device='cuda')
            valid=t.zeros_like(ids,dtype=t.bool);place=[]
            for j,q in enumerate(qs):
                n=len(q['input_ids'])
                ids[j,-n:]=t.tensor(q['input_ids'],device='cuda');valid[j,-n:]=True
                place.append([208-n+x for x in q['sites']])
            i=t.arange(8,device='cuda')[:,None];j=t.tensor(place,device='cuda')
            h=m.decoder.embed_tokens(ids);pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
            mask=valid[:,None,None,:]&t.ones((208,208),device='cuda',dtype=t.bool).tril()
            bits=lambda x:x.contiguous().view(t.uint16).cpu().numpy()
            field=np.empty((8,41,5,5120),dtype='<u2');field[:,0]=bits(h[i,j])
            for b in range(40):
                with m.block(b) as layer:
                    q,k,v=m.qkv(layer,h,m.rope(h,pos));att=m.attention(layer,q,k,v,mask)
                    if b==39:
                        post=h+layer.self_attn.o_proj(att.reshape_as(h));pre=bits(post[:,-1])
                    h=m.residual(layer,h,att);field[:,b+1]=bits(h[i,j])
                if b%5==0 or b==39:progress('Nandina red/white original sites',b+1,40,start,m)
            logits=m.logits(h[:,-1].contiguous())
            first=logits.argmax(-1).tolist();native=logits[:,[1151,5782]].float().cpu().numpy()
            np.savez_compressed(work/'native.npz',ids=[q['case_id'] for q in qs],sites=[q['sites'] for q in qs],hs=field,pre=pre,first=first,logits=native)
        finally:m.close()


def decode(field,w,eps):
    a=base.organ.unpack(field)
    return (a@w)/np.sqrt(np.mean(a*a,axis=-1)+eps)


def axis_onsets(l,c):
    delta=c-l
    above=delta>=.5
    triple=next((k for k in range(39) if np.all(above[k:k+3])),None)
    split=(l<=-.25)&(c>=.25)
    sustained=next((k for k in range(41) if np.all(split[k:])),None)
    return dict(first_three=triple,persistent_separation=sustained)


def score(work,qs):
    w=(base.organ.matrix('lm_head.weight',[1151,5782])*base.organ.matrix('model.norm.weight'))
    w=w[0]-w[1];eps=read(MDL/'config.json')['rms_norm_eps']
    src={q['case_id']:q for q in lines(base.prior.OUT/'questions.jsonl')}
    real={q['case_id']:q for q in lines(SRC/'case_results.jsonl')}
    idx={q['case_id']:i for i,q in enumerate(qs)}
    assert len(idx)==8
    with np.load(work/'native.npz',allow_pickle=False) as z:
        assert z['ids'].tolist()==list(idx) and z['sites'].tolist()==[q['sites'] for q in qs]
        field=z['hs'];raw=z['logits'];first=z['first'];pre=z['pre']
    old_q=[q for q in lines(ORIGINAL/'questions.jsonl') if q['case_id'] in idx]
    assert len(old_q)==4 and all(q['sites']==qs[idx[q['case_id']]]['sites'][2:] for q in old_q)
    found=set();tech={}
    for n in sorted(ORIGINAL.glob('fields-*.npz')):
        with np.load(n,allow_pickle=False) as z:
            ids=z['case_ids'].tolist()
            hits=[(j,c) for j,c in enumerate(ids) if c in idx]
            if not hits:continue
            old_field=z['hs']
            for j,c in hits:
                assert np.array_equal(old_field[j],field[idx[c],:,2:,:]),c
                found.add(c)
    assert len(found)==4
    assert all(int(first[i])==real[q['case_id']]['first_token_id'] for i,q in enumerate(qs))
    with np.load(SRC/'held-B39.npz',allow_pickle=False) as z:
        ids=z['ids'].tolist();oldpre=z['post'];oldy=z['y']
        for c,i in idx.items():
            j=ids.index(c);assert np.array_equal(pre[i],oldpre[j]) and np.array_equal(field[i,-1,-1],oldy[j])
    by={(q['frame'],q['part'],q['mode']):i for i,q in enumerate(qs)}
    for (k,p,m),i in by.items():
        other=by[k,'fruit' if p=='flower' else 'flower',m]
        assert np.array_equal(field[i,:,:3],field[other,:,:3])
        assert np.array_equal(field[i,:,0],field[by[k,p,'latin' if m=='common' else 'common'],:,0])
    value=decode(field,w,eps);prevalue=decode(pre,w,eps)
    tech.update(overlap_rows=len(found),overlap_boundaries=41,overlap_sites=3,first_tokens_equal=8,
                b39_pre_and_post_equal=8,prefix_checks=True,max_native_lens_margin_error=float(np.max(abs(value[:,-1,-1]-(raw[:,0]-raw[:,1])))))
    rows=[]
    def pair(a,b,v1,v2,labels):
        assert a['mode']=='latin' and b['mode']=='common'
        assert a['refs']==b['refs'] and a['actual_input'].replace('\nPlant: '+a['display']+'.','\nPlant: <name>.')==b['actual_input'].replace('\nPlant: '+b['display']+'.','\nPlant: <name>.')
        return dict(genus=a['genus'],taxon=a['noun'],frame=a['frame'],part=a['part'],ids=[a['case_id'],b['case_id']],
                    prompts=[a['actual_input'],b['actual_input']],answers=[a['answer'],b['answer']],first=[a['first'],b['first']],refs=a['refs'],
                    names=[a['display'],b['display']],sites=labels,latin=v1.T.tolist(),common=v2.T.tolist(),
                    onsets={s:axis_onsets(v1[:,j],v2[:,j]) for j,s in enumerate(labels)},
                    excluded=[sorted(set(q['hints']+q['explicit_hues'])) for q in (a,b)])
    for (k,p,m),i in sorted(by.items()):
        if m!='latin':continue
        j=by[k,p,'common'];a,b=[src[qs[v]['case_id']] for v in (i,j)]
        rows.append(pair(a,b,value[i],value[j],SITES)|dict(cohort='index',pre_b39=[float(prevalue[i]),float(prevalue[j])],
              native_final_margins=[float(raw[v,0]-raw[v,1]) for v in (i,j)],positions=[qs[v]['sites'] for v in (i,j)]))
    # Freeze the per-organ and per-frame majority of the clean discovery genera before scoring the extra cohort.
    old_pairs=[r for r in lines(base.OUT/'case_results.jsonl') if r['cohort']=='discovery']
    assert len({r['genus'] for r in old_pairs})==16
    with np.load(SRC/'discovery-B39.npz',allow_pickle=False) as z:
        ids=z['ids'].tolist();discovery=dict(zip(ids,decode(z['y'],w,eps)))
    majority={}
    for p in ('flower','fruit'):
        for k in (0,1):
            ds=[discovery[r['ids'][1]]-discovery[r['ids'][0]] for r in old_pairs if (r['part'],r['frame'])==(p,k)]
            support=[v for v in ds if abs(v)>=.5]
            majority[f'{p}/{k}']=dict(n=len(support),positive=sum(float(v)>0 for v in support),sign=float(np.sign(sum(np.sign(v) for v in support))))
    save(work/'discovery-baseline.json',majority)
    extra_q={r['case_id']:r for r in lines(EXTRA/'questions.jsonl') if r['cohort']=='new'}
    outputs={r['case_id']:r for r in lines(EXTRA/'case_results.jsonl')}
    cached={};lookup={}
    assert len(extra_q)==384 and len({src[c]['genus'] for c in extra_q})==48
    assert {src[c]['genus'] for c in extra_q}.isdisjoint(q['genus'] for q in src.values() if q['cohort'] in ('held','discovery'))
    for shard in sorted(EXTRA.glob('fields-*.npz')):
        with np.load(shard,allow_pickle=False) as z:
            ids=z['case_ids'].tolist()
            if not any(c in extra_q for c in ids):continue
            data=z['hs'];sites=z['sites']
            for j,c in enumerate(ids):
                if c not in extra_q:continue
                assert c not in cached
                q=extra_q[c];s=src[c]
                assert q['input_ids']==s['input_ids'] and q['actual_input']==s['actual_input'] and sites[j].tolist()==q['sites']
                assert outputs[c]['generated']==s['generated'] and outputs[c]['first']==s['first']
                cached[c]=decode(data[j],w,eps)
                lookup[s['genus'],s['part'],s['frame'],s['mode']]=c
    assert len(cached)==len(lookup)==384
    for (g,p,k,m),c in sorted(lookup.items()):
        if m!='latin':continue
        other=lookup[g,p,k,'common']
        a,b=src[c],src[other]
        assert cached[c][0,-1]==cached[other][0,-1]
        rows.append(pair(a,b,cached[c],cached[other],SITES[2:])|dict(cohort='extra',pre_b39=None,native_final_margins=None,
               positions=[extra_q[v]['sites'] for v in (c,other)]))
    panels={}
    for p in ('flower','fruit'):
        for k in (0,1):
            cell=[r for r in rows if (r['cohort'],r['part'],r['frame'])==('extra',p,k) and not any(r['excluded'])]
            x=np.array([np.subtract(r['common'][-1],r['latin'][-1]) for r in cell])
            mask=abs(x[:,-1])>=.5
            target=np.sign(x[mask,-1]);pred=np.sign(x[mask,32])
            prior=majority[f'{p}/{k}']['sign']
            measure=lambda a: np.where(a==0,.5,(a==target).astype(float))
            accuracy=measure(pred);control=measure(prior);d=accuracy-control
            wins=int(np.sum(d>0));n=int(np.sum(d!=0));pv=min(1.,4*binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
            acc=float(accuracy.mean()) if len(accuracy) else None
            gain=float(d.mean()) if len(d) else None
            panels[f'{p}/{k}']=dict(clean=len(cell),eligible=int(mask.sum()),positive=int(np.sum(target>0)),accuracy=acc,
                prior_accuracy=float(control.mean()) if len(control) else None,gain=gain,adjusted_p=pv,
                passed=bool(len(d)>=12 and min(sum(target>0),sum(target<0))>=3 and acc>=.75 and gain>=.1 and pv<=.05),
                actual_word_changes=sum(r['answers'][0]!=r['answers'][1] for r in cell),actual_red_white_swaps=sum(set(v.strip().lower() for v in r['answers'])=={'red','white'} for r in cell))
    write_questions(work/'case_results.jsonl',rows)
    save(work/'conclusion.json',dict(technical=tech,panels=panels,passed=all(p['passed'] for p in panels.values()),
        reference='Previously exposed, disjoint from fitting. Actual lexical output and restricted margin evaluated separately.',gpu_limit_seconds=BUDGET))
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    (work/'replay-3d.html').write_text(HTML.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',json.dumps(rows,ensure_ascii=False).replace('</','<\\/')),encoding='utf8')


def main():
    action=sys.argv[1]
    if action=='launch':return launch()
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    policy=read(OUT/'protocol.json')
    assert file_sha(qp)==policy['dataset']['questions_file_sha256'] and file_sha(Path(__file__))==policy['entrypoint_sha256']
    assert file_sha(HTML)==policy['analysis']['selection']['files'][HTML.name]
    qs=lines(qp)
    if action=='capture':
        capture(work,qs);return
    assert action=='worker'
    files=[]
    def keep(n,role):
        files.append(dict(path=n,role=role,retention='important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=files))
    for n in ('proposal.json','centre-search.json'):
        shutil.copyfile(OUT/n,work/n);keep(n,'reproducibility')
    print('Nandina technical replication 0/40 blocks, 8 prompts, one bounded native forward.',flush=True)
    start=monotonic()
    subprocess.run([sys.executable,'-B','-u',__file__,'capture'],timeout=BUDGET,check=True)
    elapsed=monotonic()-start
    keep('native.npz','native_field')
    print(f'GPU worker closed after {elapsed:.1f}s; CPU readback and original 48-genus prediction.',flush=True)
    with threadpool_limits(limits=4):score(work,qs)
    for n,role in [('discovery-baseline.json','reproducibility'),('conclusion.json','results'),('case_results.jsonl','case_results'),('replay-3d.html','derived')]:keep(n,role)
    summary=read(work/'conclusion.json');summary['gpu_worker_wall_seconds']=elapsed;save(work/'conclusion.json',summary)
    print('Written same-question replay and all four held panel scores.',flush=True)


if __name__=='__main__':raise SystemExit(main())
