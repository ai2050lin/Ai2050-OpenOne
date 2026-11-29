"""Reconstruct only the approved source rows and make fixed donor forecasts."""
from collections import defaultdict
import math
from zipfile import ZipFile
import numpy as np
from threadpoolctl import threadpool_limits
from epithet_wording_repeat import OUT,WORK,ARC,PRIOR,RECT,RECT_WORK,allowed_rows,read,save,lines,write_lines,file_sha
from colour_community_fields import bits

def fetch_rows(path, requests, target):
    ordered=sorted(requests)
    assert len({row for row,_,_ in ordered})==len(ordered)
    with ZipFile(path) as zipfile:
        for member in ('ids','a'):
            with zipfile.open(member+'.npy') as stream:
                assert np.lib.format.read_magic(stream)==(1,0)
                shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
                origin=stream.tell();stride=math.prod(shape[1:])*dtype.itemsize
                assert not fortran and (member=='ids' or (dtype==np.uint16 and shape[1:]==(17408,)))
                for row,i,key in ordered:
                    assert 0<=row<shape[0]
                    stream.seek(origin+row*stride)
                    value=np.frombuffer(stream.read(stride),dtype=dtype)
                    if member=='ids':assert str(value[0])==key
                    else:target[i]=value

def extract(qs,results):
    par=read(OUT/'history.json')['parents'];dirs={par[ARC.name]['run']:(WORK,par[ARC.name]),par[RECT.name]['run']:(RECT_WORK,par[RECT.name])}
    # No question data outside the allowlist is deserialized.
    raw=np.zeros((len(qs),17408),dtype='u2');requests=defaultdict(list);ptr={}
    for i,q in enumerate(qs):
        key=q['case_id'];r=results[key];rid=r['source_run'];legacy=q['legacy']
        src=legacy['case'] if legacy else key
        assert rid in dirs and (rid==legacy['run'] if legacy else rid==par[ARC.name]['run'])
        file,row=r['raw'];requests[rid,file].append((row,i,src));ptr[key]=dict(run=rid,file=file,row=row,source_case=src)
    for (rid,n),req in requests.items():
        d,h=dirs[rid];assert file_sha(d/n)==h['files'][n]
        fetch_rows(d/n,req,raw)
    qs_old={r['case_id']:r for r in lines(PRIOR/'questions.jsonl')}
    assert file_sha(PRIOR/'native.npz')==par[PRIOR.name]['files']['native.npz']
    with np.load(PRIOR/'native.npz',allow_pickle=False) as old:
        ids={k:i for i,k in enumerate(old['ids'].tolist())};a=old['a'];n=0
        for i,q in enumerate(qs):
            if not q['legacy']:continue
            k=q['legacy']['case'];v=qs_old[k]
            assert v['input_ids']==q['input_ids'] and v['actual_input']==q['actual_input'] and v['prompt']==q['prompt']
            assert np.array_equal(a[ids[k]],raw[i]);n+=1
        assert n==384
    save(OUT/'sources.json',dict(shards=[dict(run=rid,file=f,source_sha=dirs[rid][1]['files'][f],selected=len(req)) for (rid,f),req in requests.items()],legacy_bit_exact=n))
    return raw,ptr

def pair_indices(qs):
    by={(q['family_id'],q['i'],q['frame'],q['j']):i for i,q in enumerate(qs)};edges={}
    for (fam,g,f,j),left in by.items():
        if j:continue
        right=by[fam,g,f,1];qa,qb=qs[left],qs[right]
        assert qa['genus']==qb['genus'] and qa['g_positions']==qb['g_positions'] and qa['e_positions']==qb['e_positions']
        assert qa['input_ids'][:qa['e_positions'][0]]==qb['input_ids'][:qb['e_positions'][0]] and qa['input_ids'][qa['e_positions'][-1]+1:]==qb['input_ids'][qb['e_positions'][-1]+1:]
        assert qa['prompt'].replace(qa['noun'],'[NAME]')==qb['prompt'].replace(qb['noun'],'[NAME]')
        edges[fam,g,f]=[left,right]
    assert len(edges)==576
    return edges

def run(p):
    from epithet_repeat_score import evaluate
    with threadpool_limits(limits=4):
        print('1/4 核对开放家族、原题与 BF16 数值来源',flush=True)
        qs=lines(OUT/'questions.jsonl');assert file_sha(OUT/'questions.jsonl')==p['dataset']['questions_file_sha256']
        rs={r['case_id']:r for r in allowed_rows(WORK/'case_results.jsonl',{q['family_id'] for q in qs})}
        assert len(rs)==len(qs)==1152
        raw,ptr=extract(qs,rs)
        np.savez_compressed(OUT/'native.npz',ids=[q['case_id'] for q in qs],a=raw)
        indices=pair_indices(qs);vals=bits(raw).astype('f8')
        def delta(key):
            left,right=indices[key]
            return vals[right]-vals[left]
        families={q['family_id']:q['stage'] for q in qs}
        donors={(family,g):(delta((family,g,0))+delta((family,g,1)))/2 for family in families for g in (0,1)}
        def calibrate(peer):
            xy=xx=0.
            for family,stage in families.items():
                if stage!='discovery':continue
                for g in (0,1):
                    donor=donors[family,1-g if peer else g]
                    for frame in (2,3):
                        xy+=float(donor@delta((family,g,frame)));xx+=float(donor@donor)
            assert xx>0
            return dict(xy=xy,xx=xx,coefficient=float(np.clip(xy/xx,0,1.5)))
        cal={n:calibrate(n=='peer') for n in ('own','peer')};save(OUT/'fit.json',cal)
        print('2/4 训练缩放已冻结，仅用供体问法的两个原生差值生成预测',flush=True)
        donor_keys=sorted(donors)
        test_keys=[(f,g) for f,g in donor_keys if families[f]=='confirm']
        own_s=cal['own']['coefficient'];peer_s=cal['peer']['coefficient']
        # One immutable forecast per genus applies to all four held wordings.
        targets=['own','peer','own_scaled','peer_scaled','own_first','peer_first','common','zero']
        def forecasts(f,g):
            x,z=donors[f,g],donors[f,1-g]
            return dict(own=x,peer=z,own_scaled=own_s*x,peer_scaled=peer_s*z,own_first=delta((f,g,0)),peer_first=delta((f,1-g,0)),common=(x+z)/2,zero=np.zeros_like(x))
        # Only donor data and fit parameters enter this compact forecast representation.
        manifest=[]
        for f,g in test_keys:
            own=[[qs[i]['case_id'] for i in indices[f,g,frame]] for frame in (0,1)]
            peer=[[qs[i]['case_id'] for i in indices[f,1-g,frame]] for frame in (0,1)]
            manifest.append(dict(family=f,genus_index=g,own=own,peer=peer,methods=targets))
        write_lines(OUT/'frozen-forecasts.jsonl',manifest)
        print('3/4 以真实目标原值和原答评分，分别保存匹配与不匹配记录',flush=True)
        from epithet_repeat_score import score
        edges=[];interaction=[]
        def firsts(k):return tuple(rs[qs[i]['case_id']]['first_token_id'] for i in indices[k])
        for (f,g,w),ii in sorted(indices.items()):
            l,r=ii;rr=[rs[qs[i]['case_id']] for i in ii]; labels=firsts((f,g,w))
            own_words=[firsts((f,g,d)) for d in (0,1)];peer_words=[firsts((f,1-g,d)) for d in (0,1)]
            held=families[f]=='confirm' and w>=2
            e=dict(id=f'{f}/F{w+1}/g{g}',family=f,stage=families[f],genus_index=g,frame=w,ids=[qs[i]['case_id'] for i in ii],
                names=[qs[i]['noun'] for i in ii],outputs=[v['output'] for v in rr],first_ids=list(labels),references=[qs[i]['expected'] for i in ii],
                grades=[qs[i]['grade'] for i in ii],correct=[rs[qs[i]['case_id']]['word']==qs[i]['expected'] for i in ii],
                is_held=held,donor_tokens=own_words,peer_tokens=peer_words,donors_match=own_words==peer_words,
                strict_match=all(t==labels for t in own_words+peer_words),changes=labels[0]!=labels[1])
            if held:
                real=delta((f,g,w));pred=forecasts(f,g);e['scores']={n:score(real,y) for n,y in pred.items()}
                e['rms']={n:float(np.sqrt((y*y).mean())) for n,y in [('target',real),('own',pred['own']),('peer',pred['peer'])]}
                if g==1:
                    x=real-delta((f,0,w));other=forecasts(f,0)
                    interaction.append(dict(family=f,frame=w,scores={n:score(x,y-other[n]) for n,y in pred.items()}))
            edges.append(e)
        write_lines(OUT/'pairs.jsonl',edges);write_lines(OUT/'interactions.jsonl',interaction)
        cases=[]
        for q in qs:
            key=q['case_id'];r=rs[key];assert r['first_token_id']==r['generated_ids'][0] and q['noun']==r['noun']
            held=q['stage']=='confirm' and q['frame']>=2
            reason=None if held else ('供体问法，未作留出评分' if q['frame']<2 else '发现家族，未作留出评分')
            cases.append(q|dict(original=ptr[key],first_token_id=r['first_token_id'],output=r['output'],generated_ids=r['generated_ids'],
                eos=r['eos'],position=len(q['input_ids'])-1,input_token=q['input_ids'][-1],missing_forecast=reason))
        write_lines(OUT/'case_results.jsonl',cases)
        result=evaluate(edges,interaction);save(OUT/'conclusion.json',result)
        print('4/4 完成留出与家族区间，主门',result['primary_gate'],'严格匹配门',result['strict_gate'],flush=True)
