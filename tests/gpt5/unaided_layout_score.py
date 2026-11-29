"""Recompute the frozen layout controls against retained native tensors."""
import shutil
import subprocess
import numpy as np

from unaided_native_layout import ROOT,MODEL,COLORS,ENTRY,FIELDS,STARTS,PARENT,read,save,lines,write_lines,file_sha


def floats(a):
    return (a.astype(np.uint32)<<16).view(np.float32)


def score(w):
    meta=read(w/'native.json'); qs=lines(w/'questions.jsonl');ans=lines(w/'native-answers.jsonl')
    prior={r['case_id']:r for r in lines(PARENT/'case_results.jsonl')}
    prior_scores=read(PARENT/'variant-readout.json')['results']
    prior_fields={}; common=('embed','before20','write20','after20','after39')
    for name in read(PARENT/'native.json')['files']:
        with np.load(PARENT/name,allow_pickle=False) as f:
            values={k:f[k] for k in common}
            for idx,cid in enumerate(f['ids'].tolist()):prior_fields[cid]={k:v[idx] for k,v in values.items()}
    choices=read(w/'protocol.json')['analysis']['selection']['choices']
    prov=dict(git_sha=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              git_dirty=bool(subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'status','--short','--untracked-files=no'],cwd=ROOT)),
              model_revision=read(w/'protocol.json')['acquisition']['model_snapshot'],model_path=str(MODEL),seed=3207)
    tensors={}; rows=[]
    for name,h in meta['files'].items():
        assert file_sha(w/name)==h
        with np.load(w/name,allow_pickle=False) as f:
            values={key:f[key] for key in (*FIELDS,'logits')}
            for j,cid in enumerate(f['ids'].tolist()):
                tensors[cid]={k:v[j] for k,v in values.items()}
    keys=(*FIELDS,'logits'); old_replay=[]; by={}; first_div=[]; pair_controls=[];prefixes=[]
    for q,a in zip(qs,ans,strict=True):
        cid=q['case_id'];assert cid==a['case_id'];data=tensors[cid]; logits=floats(data['logits'])
        assert logits.argmax()==a['first_id'] and np.isfinite(logits).all()
        variants={k:logits[is_].tolist() for k,is_ in zip(COLORS,choices,strict=True)}
        assert variants==a['variants']
        before,write=floats(data['before20']),floats(data['write20']);summed=(before+write).view(np.uint32)
        assert np.array_equal(((summed+0x7fff+((summed>>16)&1))>>16).astype(np.uint16),data['after20'])
        r={key:q[key] for key in ('source','case_id','id','part','frame','layout','rotation','repeat','start','row','noun')}
        r.update(first_id=a['first_id'],first_text=a['first_text'],green=max(variants['green']),yellow=max(variants['yellow']),
                 gap=max(variants['green'])-max(variants['yellow']),prefix_qkv=a['prefix_qkv'],provenance=prov)
        by[q['source'],q['layout'],q['rotation'],q['repeat']]=r;rows.append(r)
        if q['layout']=='native' and q['rotation']==0:
            src=q['source'];old_replay.append(dict(source=src,fields={k:np.array_equal(data[k],prior_fields[src][k]) for k in common},
                first=r['first_id']==prior[src]['first_id'],variants=variants==prior_scores[src]['variants']))
    sources=sorted({r['source'] for r in rows}); assert len(sources)==8 and len(by)==len(tensors)==104
    for src in sources:
        anchor=by[src,'right0',0,0]
        for layout in STARTS:
            a=by[src,layout,0,0];b=by[src,layout,3,0]
            for kind,x,y in [('row',a,b)]+([('repeat',anchor,by[src,'right0',0,1])] if layout=='right0' else []):
                pair_controls.append(dict(source=src,layout=layout,kind=kind,qkv=x['prefix_qkv']==y['prefix_qkv'],
                    exact={k:np.array_equal(tensors[x['case_id']][k],tensors[y['case_id']][k]) for k in keys}))
            x,y=tensors[anchor['case_id']],tensors[a['case_id']]
            first_div.append(dict(source=src,layout=layout,offset=a['start'],qkv_same=anchor['prefix_qkv']==a['prefix_qkv'],
                unequal_name={k:int((x[k][0]!=y[k][0]).sum()) for k in FIELDS},
                first_unchanged=anchor['first_id']==a['first_id']))
    for layout in STARTS:
        for name in ('hayward','hort'):
            for frame in (0,1):
                a=by[f'{name}/{frame}/0',layout,0,0];b=by[f'{name}/{frame}/1',layout,0,0]
                x,y=tensors[a['case_id']],tensors[b['case_id']]
                prefixes.append(dict(name=name,frame=frame,layout=layout,same_start=a['start']==b['start'],
                   qkv_same=a['prefix_qkv']==b['prefix_qkv'],equal={k:np.array_equal(x[k][0],y[k][0]) for k in FIELDS}))
    frames=[]
    for f in (0,1):
        first,second=[{k:by[f'{noun}/{f}/1',k,0,0]['gap'] for k in STARTS} for noun in ('hayward','hort')]
        def old(noun):
            r=prior[f'{noun}/{f}/1']['scores'];return r['green']-r['yellow']
        original=old('hayward')-old('hort'); d={k:first[k]-second[k] for k in STARTS}
        # Include both row rotations and the exact repeat in the worst-case envelope.
        h,t=[[r['gap'] for r in rows if r['id']==noun and r['frame']==f and r['part']=='outer flesh'] for noun in ('hayward','hort')]
        worst=min(h)-max(t);deviation=max(abs(v-original) for v in d.values())
        frames.append(dict(frame=f,hayward=[min(h),max(h)],hort=[min(t),max(t)],original=original,paired=d,
            lower=worst,upper=max(h)-min(t),all_favour_green=min(h+t)>0,lower_ge_1=worst>=1,
            max_paired_deviation=deviation,within_half_logit=deviation<=.5))
    tech=dict(repeat_and_row_exact=all(all(z['exact'].values()) and z['qkv'] for z in pair_controls),
        fixed_start_prefix_exact=all(all(z['equal'].values()) and z['qkv_same'] for z in prefixes if z['same_start']),
        parent_replay_exact=all(all(z['fields'].values()) and z['first'] and z['variants'] for z in old_replay),
        all_winners_stable=all(len({r['first_id'] for r in rows if r['source']==s})==1 for s in sources))
    save(w/'validation.json',dict(source_replays=old_replay,row_repeat=pair_controls,prefix_pairs=prefixes,offset_changes=first_div,
           geometry_and_real_token_masks=104,b20_roundtrip_coords=len(qs)*4*5120,all_logits_rechecked=104))
    save(w/'conclusion.json',dict(run=read(w/'registration.json')['id'],objective='相同无档案输入下的数值稳定性',provenance=prov,
        independent_prompts=8,crop_families=1,observations=len(rows),technical=tech,frames=frames,
        source_behavior_gate=read(PARENT/'conclusion.json')['passed'],new_free_answers=0,interventions=0))
    write_lines(w/'case_results.jsonl',rows)
    roles={n:'native_field' for n in meta['files']}
    roles.update({'native.json':'reproducibility','validation.json':'evidence','native-answers.jsonl':'evidence'})
    for n in ('registration.json','preflight.json','history.json'):roles[n]='reproducibility'
    for n in read(w/'protocol.json')['analysis']['selection']['dependencies']:
        f=ROOT/n;shutil.copyfile(f,w/f.name);roles[f.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
    print('Recomputed 104 full vocabulary first-token winners and layout controls.',tech,frames,flush=True)
