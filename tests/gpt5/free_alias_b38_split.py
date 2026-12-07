"""Measure the B38 attention and MLP writes under prefix-aligned, option-free plant aliases."""
import argparse
from collections import defaultdict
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
import free_red_white_aligned_prefix as aligned
from green_source_shape_technical import (CENTER,MDL,TOKEN_FILE,Center,Client,GpuLease,assert_closed,bounded_engine,
    checked_dir,digest,file_sha,read,save,snapshot,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

old=aligned.old
HERE=aligned.HERE
OUT=HERE/'result/free_alias_b38_split_v1'
SCRIPT=HERE/'free_alias_b38_split.py'
VIEW=HERE/'free_alias_b38_split.html'
METHOD='free-alias-b38-split.v1'
LIMIT={'pilot':90,'cohort':480}
STEPS=['hs32','hs38','post_attention38','hs39','hs40']
RULE=dict(
    material='Index Nandina eight prompts; original sixteen discovery genera and all 44 previously opened, genus-disjoint supplemental genera with no prior cue or explicit hue in either name. Exclude whole genus if any of its eight rows fails lexical rule. Use two aliases x two organs x two frames. Same species, GBIF ID, documentary authority URL, organ and frame; no card or colour options. Do not screen on observed answers or scores. Keep new and discovery separate. Population is documentary possible colours.',
    measurement='One batch per genus, both names at the longer name physical start within each frame. Capture five actual boundaries at the pre-name and pre-answer tokens; at the answer capture ALL B38 weighted-attention channels before O, raw gate, raw up and native gated product. Record genuine first step over full vocabulary, red/white native logits. Archived continuations are identified separately. Repeated layout (all starts three places earlier) for Nandina and first two lexicographically sorted genera in each cohort. Retain model-drift or output changes. No ablation.',
    technical='Index phase 90s GPU watchdog: match every original question/token, both layouts, all five formerly measured answer/prefix overlap boundaries where available (hs32,hs38,hs39,hs40), and every first token bitwise. In EVERY batch require bit-identical before-name values across aliases at all five captured boundaries. Verify physical and token prefix identity. In cohort require aligned free first token agrees with prior free run on >=.95 of all rows and >=.95 separately in each cohort; every disagreement is recorded. Repeated-layout first agreement >=.95 in each repeated genus cohort. Stop scoring affected data on failures. No new first word fabricated from old continuation.',
    prior='Primary: reuse Phase 3733 direction of common-minus-Latin normalized red-minus-white margin. Predict final hs40 direction before B32 (at hs[32]) in every held row with abs(final delta)>=0.5. Score ties half. Compare majority of discovery signs eligible at same threshold per organ/frame (>=3 genera). Within every panel require >=12 eligible, >=3 each sign, accuracy >=.75, >=.10 gain on majority and paired one-sided sign test corrected x4 <=.05. Labels never used for prediction. All genera have strictly aligned starts.',
    split='At B38 decompose each arm using final fixed red/white lens m(x). Attention=m(post)-m(hs38), MLP=m(hs39)-m(post). Subtract Latin from common. Telescoping includes RMS changes. Also record raw unnormalized dot products for all boundaries. To predict final alias margin on ALL eligible lexical rows (no outcome filter), compare measured hs39 vs hs38+attention or hs38+MLP. For each variant add median training residual on same organ/frame; never fit held. Per removed term test >=10% MAE reduction and exact paired one-sided p times 8 <=.05 on EVERY panel. These are fixed partial readouts, not intervened model outputs. Report event counts when opposite native red/white preferences, each at least .25, first appear at attention or MLP, positives and negatives, and true free-word swaps independently.',
    behavior='To consider later red/white switching interventions require >=8 independent held genera with genuine aligned red/white free-first swap per organ/frame; archived whole-answer agreement and retrospective source accuracy remain separate. Keep all other outputs, failures, and held supplies. No typical-colour memory or causal conclusion from diagnostic prediction. Shape and copying have no matched records here.',
    resources='Private authorized direct routine study. GPU serial single BF16 model; pilot at most 90s then cohort at most 480s only after technical pass. Previously opened data only. External participation remains closed.')


def index_dir():
    loc=read(aligned.OUT/'run-location.json')
    return Path(read(Path(loc['record'])/'review.json')['scratch'])


def launch():
    checked_dir(OUT,2*2**30,operation='前缀对齐的B38注意力与MLP原场')
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    assert not (OUT/'run-location.json').exists()
    assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not cli.request('/runs?method='+METHOD+'&limit=1')['total']
    parents={}
    for directory,names in ((old.base.prior.OUT,['questions.jsonl','protocol.json']),(old.SRC,['questions.jsonl','case_results.jsonl','reference-facts.zip']),
                            (old.EXTRA,['questions.jsonl','case_results.jsonl','source-facts.zip'])):
        parents[directory.name]=old.base.parent(cli,directory,names)
    idx=index_dir();loc=read(aligned.OUT/'run-location.json')
    rc=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    assert rc['receipt_sha256']==read(aligned.OUT/'readback.json')['receipt_sha256']
    hashes={a['name']:a['sha256'] for a in rc['artifacts']}
    assert all(file_sha(idx/n)==hashes[n] for n in ('questions.jsonl','layout-0.npz','layout-1.npz','protocol.json','conclusion.json'))
    parents['index']=dict(receipt=rc['receipt_sha256'],run=loc['run_id'],files={n:hashes[n] for n in ['layout-0.npz','layout-1.npz','protocol.json','conclusion.json','questions.jsonl']})
    plan=read(idx/'protocol.json');acq=plan['acquisition']
    assert snapshot(MDL)==acq['model_snapshot'] and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    all_rows=lines(old.base.prior.OUT/'questions.jsonl')
    cohorts=defaultdict(list);excluded=[]
    for r in all_rows:
        if r['cohort'] in ('discovery','new') or r['genus']=='Nandina':cohorts[r['genus']].append(r)
    qs=[]
    for genus,rows in sorted(cohorts.items()):
        assert len(rows)==8 and len({(r['gbif'],r['noun'],r['source']) for r in rows})==1
        assert len({(r['mode'],r['frame'],r['part']) for r in rows})==8
        flags=sorted({h for r in rows for h in r['hints']+r['explicit_hues']})
        if flags:
            excluded.append(dict(genus=genus,flags=flags));continue
        for r in sorted(rows,key=lambda r:(r['mode'],r['frame'],r['part'])):
            assert r['source'].startswith('https://') and r['gbif']
            sites=old.location(r,tok)
            qs.append({k:r[k] for k in ['case_id','actual_input','input_ids','names','genus','noun','display','mode','frame','part','family','source','gbif','refs','length'] if k in r}|
                dict(sites=[sites[0],sites[-1]],split='index' if genus=='Nandina' else r['cohort'],archived_first=r['first'],archived_answer=r['answer'],archived_generated=r['generated'],archived_valid=r['valid']))
    split={s:sorted({q['genus'] for q in qs if q['split']==s}) for s in ('index','discovery','new')}
    assert [len(split[k]) for k in ('index','discovery','new')]==[1,16,44]
    assert len(set(sum(split.values(),[])))==61
    repeated=split['index']+split['discovery'][:2]+split['new'][:2]
    write_questions(OUT/'questions.jsonl',qs)
    policy=dict(rules=RULE,parents=parents,split=split,repeated=repeated,excluded=excluded,budget=LIMIT,
        dependencies={p.name:file_sha(p) for p in (SCRIPT,VIEW,old.SCRIPT,aligned.SCRIPT,HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py')},
        search=file_sha(OUT/'centre-search.json'))
    save(OUT/'proposal.json',policy)
    code=file_sha(SCRIPT);sha=file_sha(OUT/'questions.jsonl')
    plan.update(title='前缀对齐后的跨属红白预测与B38注意力、MLP写入分解',objective=RULE['prior'],criteria=RULE['technical']+' '+RULE['split']+' '+RULE['behavior'],
       hypothesis='An early red/white alias margin generalizes, and one or both observed B38 writes improve predictions of final margin within fixed conditions.',
       principle=RULE['measurement'],alternatives='General botanical or word priors, tensor position, normalization and late lexical decisions.',
       dataset=plan['dataset']|dict(id='aligned-plant-alias-b38-write',case_count=len(qs),questions_file_sha256=sha,content_sha256=sha,
              split_manifest_sha256=digest(split),exposure='Opened archive; Nandina is index, 16 discovery and 44 disjoint replication genera.'),
       acquisition=acq|dict(code_sha256=code,entrypoint_sha256=code,questions_file_sha256=sha,environment_sha256=digest(old.layers.runtime_identity()),
           inputs_sha256=digest([q['input_ids'] for q in qs]),generation=dict(script_args=['worker'],greedy_steps=1,batch=8,width=208,padding='paired names same physical start'),
           capture=dict(layers=[31,37,38,39],readouts=['pre_name','answer'],boundary='Native hs32/38/B38-post-attention/hs39/40 and B38 pre-O head channels plus G/U/A at answer')),
       analysis=dict(method_version=METHOD,selection=policy,scoring_sha256=digest(RULE),code_sha256=code,
                     required_artifact_roles=['questions','case_results','results','native_field','reproducibility','log']),entrypoint_sha256=code)
    validate_plan(plan);save(OUT/'protocol.json',plan);save(OUT/'preflight.json',cli.preflight(plan))
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=2.,
       archive_decision='new_acquisition',archive_reason='已知原属只有三对在旧布局等长。用同列前缀补足已存原题的缺失对照与B38子层，保留原始首词。',
       archive_source_run_id='',center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return old.layers.routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def capture(work,qs,policy,stage):
    import torch as t
    sys.path.insert(0,str(HERE.parent/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    start=monotonic();assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    names=policy['split']['index'] if stage=='pilot' else policy['split']['discovery']+policy['split']['new']
    bits=lambda v:v.contiguous().view(t.uint16).cpu().numpy()
    with GpuLease(),t.inference_mode():
        m=bounded_engine(Engine)()
        try:
            batches=[];row=t.arange(8,device='cuda')
            for genus in names:
                batch=[q for q in qs if q['genus']==genus];assert len(batch)==8
                for shift in ([0,3] if genus in policy['repeated'] else [0]):
                    ids=t.full((8,208),m.tok.pad_token_id,dtype=t.long);valid=t.zeros_like(ids,dtype=t.bool);places=[]
                    for i,q in enumerate(batch):
                        pos=208-max(len(r['input_ids']) for r in batch if r['frame']==q['frame'])-shift
                        n=len(q['input_ids']);assert pos>=0
                        ids[i,pos:pos+n]=t.tensor(q['input_ids']);valid[i,pos:pos+n]=True
                        places.append([pos+x for x in q['sites']])
                    batches.append(dict(genus=genus,shift=shift,ids=[q['case_id'] for q in batch],x=m.decoder.embed_tokens(ids.cuda()).cpu(),
                        pos=(valid.cumsum(-1)-1).masked_fill(~valid,0),valid=valid,places=t.tensor(places,device='cuda'),
                        fields=np.empty((8,5,2,5120),dtype='<u2')))
            causal=t.ones((208,208),device='cuda',dtype=t.bool).tril()
            for b in range(40):
                with m.block(b) as layer:
                    for batch in batches:
                        h=batch['x'].cuda();places=batch['places'];ans=places[:,-1];loc=(row[:,None],places)
                        q,k,v=m.qkv(layer,h,m.rope(h,batch['pos'].cuda()))
                        heads=m.attention(layer,q,k,v,batch['valid'].cuda()[:,None,None,:]&causal)
                        if b==38:
                            flattened=heads.reshape_as(h).contiguous()
                            post=h+layer.self_attn.o_proj(flattened)
                            normalized=layer.post_attention_layernorm(post)
                            gate=layer.mlp.gate_proj(normalized);up=layer.mlp.up_proj(normalized)
                            act=layer.mlp.act_fn(gate)*up
                            h=post+layer.mlp.down_proj(act)
                            batch['fields'][:,2]=bits(post[loc])
                            for label,d in [('g',gate),('u',up),('a',act),('heads',flattened)]:
                                batch[label]=bits(d[row,ans])
                        else:h=m.residual(layer,h,heads)
                        if b in (31,37,38,39):batch['fields'][:,{31:0,37:1,38:3,39:4}[b]]=bits(h[loc])
                        if b==39:
                            logits=m.logits(h[row,ans].contiguous());batch['first']=logits.argmax(-1).tolist()
                            batch['redwhite']=logits[:,[1151,5782]].float().cpu().numpy()
                        else:batch['x']=h.cpu()
                if b%4==0 or b==39:progress(f'B38 {stage}, {len(batches)} aligned batches',b+1,40,start,m)
            fields={k:np.concatenate([b[k] for b in batches]) for k in ('fields','g','u','a','heads','first','redwhite')}
            np.savez_compressed(work/(stage+'-native.npz'),ids=sum([b['ids'] for b in batches],[]),
                   shift=np.repeat([b['shift'] for b in batches],8),**fields)
        finally:m.close()


def audit(path,qs,stage):
    qmap={q['case_id']:q for q in qs}
    with np.load(path,allow_pickle=False) as z:
        ids=z['ids'].tolist();shifts=z['shift'].tolist();field=z['fields'];first=z['first']
        assert field.shape==(len(ids),5,2,5120)
        assert all(z[n].shape==(len(ids),17408) for n in ('g','u','a')) and z['heads'].shape==(len(ids),5120)
    ix={(qmap[c]['genus'],qmap[c]['frame'],qmap[c]['part'],qmap[c]['mode'],s):i for i,(c,s) in enumerate(zip(ids,shifts))}
    assert len(ix)==len(ids)
    same=0;overlap=0;rates={};repeats={}
    for (g,k,p,m,s),i in ix.items():
        if m!='latin':continue
        j=ix[g,k,p,'common',s];a,b=qmap[ids[i]],qmap[ids[j]]
        assert a['input_ids'][:a['sites'][0]+1]==b['input_ids'][:b['sites'][0]+1]
        if np.array_equal(field[i,:,0],field[j,:,0]):same+=1
    for split in {qmap[c]['split'] for c in ids}:
        members=[(key,i) for key,i in ix.items() if qmap[ids[i]]['split']==split]
        rates[split]=float(np.mean([first[i]==qmap[ids[i]]['archived_first'] for key,i in members if key[-1]==0]))
        repeats[split]=float(np.mean([first[i]==first[ix[(*key[:-1],0)]] for key,i in members if key[-1]==3]))
    if stage=='pilot':
        for layout,shift in enumerate((0,3)):
            with np.load(index_dir()/f'layout-{layout}.npz',allow_pickle=False) as z:
                oldfield=z['hs'];oldfirst=z['first']
                for j,c in enumerate(z['ids'].tolist()):
                    q=qmap[c];i=ix[q['genus'],q['frame'],q['part'],q['mode'],shift]
                    expect=np.take(np.take(oldfield[j],[32,38,39,40],axis=0),[0,4],axis=1)
                    overlap+=int(np.array_equal(expect,field[i,[0,1,3,4]]) and oldfirst[j]==first[i])
    passed=same==len(ids)//2 and min(rates.values())>=.95 and min(repeats.values())>=.95 and (stage!='pilot' or overlap==16)
    return dict(passed=passed,batches=len(ids)//8,exact_prefix=same,prefix_pairs=len(ids)//2,prior_first=rates,repeat_first=repeats,
                exact_previous_index_rows=overlap if stage=='pilot' else None)


def pair_results(work,qs):
    qmap={q['case_id']:q for q in qs}
    weight=old.base.organ.matrix('lm_head.weight',[1151,5782])*old.base.organ.matrix('model.norm.weight')
    w=weight[0]-weight[1];eps=read(MDL/'config.json')['rms_norm_eps']
    rows=[]
    for stage in ('pilot','cohort'):
        with np.load(work/(stage+'-native.npz'),allow_pickle=False) as data:
            ids=data['ids'].tolist();shifts=data['shift'].tolist();bits=data['fields'][:,:,1]
            h=old.base.organ.unpack(bits);raw=h@w;value=raw/np.sqrt(np.mean(h*h,axis=-1)+eps)
            vocab=data['first'];lg=data['redwhite'];actual=lg[:,0]-lg[:,1]
        ix={(qmap[c]['genus'],qmap[c]['part'],qmap[c]['frame'],qmap[c]['mode'],s):i for i,(c,s) in enumerate(zip(ids,shifts))}
        for (g,p,k,m,s),i in sorted(ix.items()):
            if m!='latin':continue
            j=ix[g,p,k,'common',s];a,b=qmap[ids[i]],qmap[ids[j]]
            assert a['refs']==b['refs'] and a['family']==b['family']
            mask=lambda q:q['actual_input'].replace('\nPlant: '+q['display']+'.','\nPlant: <name>.')
            assert mask(a)==mask(b)
            d=value[j]-value[i];att=d[2]-d[1];mlp=d[3]-d[2]
            assert abs(d[3]-d[1]-att-mlp)<1e-10
            sep=[int(x>=.25 and y<=-.25)-int(y>=.25 and x<=-.25) for x,y in zip(value[j],value[i])]
            rows.append(dict(genus=g,part=p,frame=k,shift=s,split=a['split'],family=a['family'],source=a['source'],ids=[ids[i],ids[j]],
                names=[a['display'],b['display']],prompts=[a['actual_input'],b['actual_input']],values=value[[i,j]].tolist(),
                raw=raw[[i,j]].tolist(),delta=d.tolist(),attention=att,mlp=mlp,sep=sep,actual_margin=actual[[i,j]].tolist(),
                measured_first=[int(vocab[i]),int(vocab[j])],archived_first=[a['archived_first'],b['archived_first']],
                documented=a['refs'],archived_answers=[a['archived_answer'],b['archived_answer']],
                archived_valid=[a['archived_valid'],b['archived_valid']],answer_pos=[a['sites'][-1],b['sites'][-1]]))
    return rows


def sign_test(delta,mult):
    n=int(sum(delta!=0));wins=int(sum(delta>0))
    return float(min(1.,mult*binomtest(wins,n,.5,alternative='greater').pvalue)) if n else 1.


def score(rows):
    panels={}
    def variants(r):
        d=r['delta']
        return [d[3],d[2],d[1]+r['mlp']]
    for part in ('flower','fruit'):
        for frame in (0,1):
            choose=lambda split:[r for r in rows if (r['split'],r['part'],r['frame'],r['shift'])==(split,part,frame,0)]
            fit,held=choose('discovery'),choose('new');assert (len(fit),len(held))==(16,44)
            train=np.array([r['delta'][-1] for r in fit])
            eligible=train[abs(train)>=.5];prior=np.sign(np.sum(np.sign(eligible)))
            offsets=np.median(train[:,None]-np.array([variants(r) for r in fit]),axis=0)
            y=np.array([r['delta'][-1] for r in held]);robust=abs(y)>=.5
            target=np.sign(y[robust]);sg=np.sign([r['delta'][0] for r in held])[robust]
            measure=lambda t:np.where(t==0,.5,(t==target).astype(float))
            acc=measure(sg);base=measure(prior);diff=acc-base
            power=len(eligible)>=3 and len(target)>=12 and min(sum(target>0),sum(target<0))>=3
            rate=float(acc.mean()) if len(acc) else None;gain=float(diff.mean()) if len(diff) else None
            projection=dict(n=len(target),positive=int(sum(target>0)),discovery_n=len(eligible),prior=int(prior),
                 accuracy=rate,baseline=float(base.mean()) if len(base) else None,gain=gain,adjusted_p=sign_test(diff,4) if power else None,
                 passed=bool(power and rate>=.75 and gain>=.1 and sign_test(diff,4)<=.05))
            pred=np.asarray([variants(r) for r in held])+offsets
            errors=abs(pred-y[:,None]);mae=errors.mean(axis=0);effects={}
            for j,key in [(1,'mlp'),(2,'attention')]:
                reduction=float(1-mae[0]/mae[j]) if mae[j]>0 else None
                pv=sign_test(errors[:,j]-errors[:,0],8)
                effects[key]=dict(mae_full=float(mae[0]),mae_without=float(mae[j]),gain=reduction,adjusted_p=pv,
                                  passed=reduction is not None and reduction>=.10 and pv<=.05)
            for i,r in enumerate(held):r['predicted_final']={'both':float(pred[i,0]),'without_mlp':float(pred[i,1]),'without_attn':float(pred[i,2])}
            swaps=[r for r in held if set(r['measured_first'])=={1151,5782}]
            panels[f'{part}/{frame}']=dict(total=len(held),direction=projection,increments=effects,median_fit_offsets=offsets.tolist(),
               first_changed=sum(r['measured_first'][0]!=r['measured_first'][1] for r in held),redwhite_swaps=len(swaps),
               behavior_passed=len(swaps)>=8,split_at_attention=sum(r['sep'][1]==0 and r['sep'][2]!=0 for r in held),
               split_at_mlp=sum(r['sep'][2]==0 and r['sep'][3]!=0 for r in held))
    return panels


def main():
    action=sys.argv[1]
    if action=='launch':return launch()
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(OUT/'protocol.json');policy=plan['analysis']['selection'];qs=lines(qp)
    assert file_sha(qp)==plan['dataset']['questions_file_sha256'] and file_sha(Path(__file__))==plan['entrypoint_sha256']
    assert file_sha(VIEW)==policy['dependencies'][VIEW.name]
    if action in ('pilot','cohort'):capture(work,qs,policy,action);return
    assert action=='worker'
    arts=[]
    def keep(name,role):
        arts.append(dict(path=name,role=role,retention='important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=arts))
    for name in ('proposal.json','centre-search.json'):
        shutil.copyfile(OUT/name,work/name);keep(name,'reproducibility')
    report=dict(technical={},worker_wall_seconds={})
    for stage in ('pilot','cohort'):
        checked_dir(work,512*2**20,operation='B38 '+stage)
        print(f'{stage} 0/40; hard GPU worker cap {LIMIT[stage]} seconds.',flush=True)
        start=monotonic()
        try:
            subprocess.run([sys.executable,'-B','-u',__file__,stage],timeout=LIMIT[stage],check=True)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            report.update(stopped=stage,reason=type(exc).__name__);save(work/'conclusion.json',report);write_questions(work/'case_results.jsonl',[report]);raise
        report['worker_wall_seconds'][stage]=monotonic()-start
        name=stage+'-native.npz';keep(name,'native_field')
        report['technical'][stage]=audit(work/name,qs,stage)
        save(work/'technical.json',report);print(stage,report['technical'][stage],flush=True)
        if not report['technical'][stage]['passed']:
            keep('technical.json','reproducibility');report['stopped']=stage
            save(work/'conclusion.json',report);write_questions(work/'case_results.jsonl',[report]);return
    keep('technical.json','reproducibility')
    with threadpool_limits(limits=4):
        rows=pair_results(work,qs);report['panels']=score(rows)
    write_questions(work/'case_results.jsonl',rows);save(work/'conclusion.json',report)
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    chart=VIEW.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (work/'replay-3d.html').write_text(chart.replace('__DATA__',json.dumps(rows,ensure_ascii=False).replace('</','<\\/')),encoding='utf8');keep('replay-3d.html','derived')
    print('Completed all four held panels and same-question replay.',flush=True)


if __name__=='__main__':raise SystemExit(main())
