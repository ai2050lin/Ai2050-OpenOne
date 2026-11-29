"""B39 local derivatives from measured BF16 endpoints. No new prompt forward."""
import time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from colour_unit_community import OUT, ROOT, file_sha, lines, read, save, write_lines

MODEL=ROOT/'models/hf/Qwen3-14B'
BASIC=set('red blue green yellow orange purple brown black white pink gray'.split())


def bits(v):
    assert v.dtype==np.uint16
    return (v.astype(np.uint32)<<16).view(np.float32)


def prepare(plan):
    from shared.dist_protocol.natural_register_runner import snapshot
    print('Checking native source files and pinned weights; 0/2 partitions.',flush=True)
    assert snapshot(MODEL)==plan['acquisition']['model_snapshot']
    src=read(OUT/'sources.json')['parents']
    dirs={tag:ROOT/s['work'] for tag,s in src.items()}
    for tag,s in src.items():
        assert all(file_sha(dirs[tag]/n)==h for n,h in s['files'].items())
    qs=lines(OUT/'questions.jsonl')
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256']
    states={}
    for tag,fn in [('objects','all-final-B39.npz'),('minerals','mineral-native.npz'),
                   *(('flower_fields',f'discovery-{n}-B39.npz') for n in (0,96,192))]:
        with np.load(dirs[tag]/fn,allow_pickle=False) as z:
            ids=z['ids'].tolist(); a=z['a']; y=z['y']
        assert a.shape==(len(ids),17408) and y.shape==(len(ids),5120)
        for j,cid in enumerate(ids):
            states['flowers' if tag=='flower_fields' else tag,cid]=a[j],y[j]
    results={tag:{r['case_id']:r for r in lines(dirs[tag]/'case_results.jsonl')} for tag in ('objects','minerals','flowers')}
    choices={tag:read(dirs[tag]/'protocol.json')['analysis']['selection']['choices'] for tag in ('objects','minerals')}
    choices['objects']=choices['objects']+read(dirs['objects']/'protocol.json')['analysis']['selection']['letters']
    weights=read(MODEL/'model.safetensors.index.json')['weight_map']
    def load(k):
        with safe_open(MODEL/weights[k],framework='pt',device='cpu') as f:
            return f.get_tensor(k)
    torch.set_num_threads(8)
    W=load('lm_head.weight'); down=load('model.layers.39.mlp.down_proj.weight').float()
    gamma=load('model.norm.weight').float()
    assert W.dtype==torch.bfloat16 and W.shape[1]==gamma.shape[0]==down.shape[0]
    return qs,states,results,choices,dirs,W,down,gamma,read(MODEL/'config.json')['rms_norm_eps']


@torch.no_grad()
def compute(inputs,split):
    qs,states,results,choices,dirs,W,down,gamma,eps=inputs
    if split=='holdout':
        assert (OUT/'frozen-edges.json').is_file()
    rows=[q for q in qs if q['split']==split]
    n=len(rows); started=time.monotonic()
    print(f'{split}: native endpoint replay for {n} cases',flush=True)
    key=lambda q:(q['source'],q['source_case'])
    A=np.stack([states[key(q)][0] for q in rows])
    y=torch.from_numpy(bits(np.stack([states[key(q)][1] for q in rows])))
    rho=(y.square().mean(1,keepdim=True)+eps).sqrt()
    norm=((y/rho).bfloat16()*gamma.bfloat16()).bfloat16().float()
    z=torch.empty((n,W.shape[0]),dtype=torch.bfloat16)
    for start in range(0,len(W),4096):
        w=W[start:start+4096].float()
        z[:,start:start+len(w)]=(norm@w.T).bfloat16()
    ids=[];out=[];flowers={}
    for i,q in enumerate(rows):
        r=results[q['source']][q['source_case']]
        if q['source']=='flowers':
            fn=r['source_batch']
            if fn not in flowers:
                with np.load(dirs['flowers']/fn,allow_pickle=False) as file:
                    flowers[fn]=file['ids'].tolist(),file['after']
            refs,raw=flowers[fn];j=r['row'];assert refs[j]==q['source_case']
            native=torch.from_numpy(bits(raw[j])).bfloat16()
            cpu_error=float((z[i].float()-native.float()).abs().max())
            z[i]=native
            target=r['generated_ids'][0];text=r['token_text'][1];full=r['output'];eos=r['eos']
            poolerr=0.;how='published full BF16 vocabulary'
        else:
            assert q['prompt']==r['input']
            if q['source']=='minerals':
                target=r['top'];scores=r['arms']['native']['scores']
            else:
                target=r['top'][0];scores=r['scores'][0]
            text=r['output'];full=None;eos=None;cpu_error=None
            trial=[float(z[i,ix].float().logsumexp(0)) for ix in choices[q['source']]]
            poolerr=float(np.max(np.abs(np.asarray(trial)-scores)))
            how='CPU readout checked against archived first ID and spelling scores'
        pred=int(z[i].float().argmax())
        word=text.strip().casefold();word='gray' if word=='grey' else word
        ids.append(target)
        out.append(q|dict(top_id=target,first=text,word=word,colour=word in BASIC,complete_answer=full,eos=eos,
            position=len(q['input_ids'])-1,input_token=q['input_ids'][-1],top_replay=pred,pool_error=poolerr,
            cpu_vs_native_max=cpu_error,native_valid=pred==target and poolerr<=.0001,
            ties=int((z[i]==z[i,target]).sum()),distribution=how,
            missing_full_reason=None if full is not None else '来源只保留实际首词，未保存完整自由回答'))
    p=z.float().softmax(1)
    meanw=torch.zeros_like(y)
    for start in range(0,len(W),4096):
        w=W[start:start+4096].float()
        meanw.add_(p[:,start:start+len(w)]@w)
    l=(W[torch.tensor(ids)].float()-meanw)*gamma
    dy=l/rho-y*(y*l).mean(1,keepdim=True)/rho.pow(3)
    attr=torch.from_numpy(bits(A))*(dy@down)
    assert torch.isfinite(attr).all()
    for i,r in enumerate(out):
        pos=torch.argsort(attr[i],descending=True,stable=True)[:8];neg=torch.argsort(attr[i],stable=True)[:8]
        r['top_units']=pos.tolist();r['negative_units']=neg.tolist()
        r['eight_positive']=bool((attr[i,pos]>0).all());r['logprob']=float(z[i,ids[i]].float()-z[i].float().logsumexp(0))
        r['row']=i
    np.savez_compressed(OUT/f'{split}-fields.npz',ids=[r['case_id'] for r in out],a=A,
                        y=y.bfloat16().view(torch.uint16).numpy(),attr=attr.numpy())
    write_lines(OUT/f'{split}-rows.jsonl',out)
    # Independent directional derivative using a complete softmax on a small
    # grid around the native logits. No GPU or upstream replay is involved.
    checks=[]
    for i in [0,len(out)//2,len(out)-1]:
        unit=out[i]['top_units'][0]
        direction=down[:,unit].double()*float(bits(A[i:i+1])[0,unit])
        state=y[i].double(); gain=gamma.double();step=1.e-4
        def norm64(t):
            return gain*t/(t.square().mean()+eps).sqrt()
        slope=(norm64(state+step*direction)-norm64(state-step*direction))/(2*step)
        deriv=0.
        for start in range(0,len(W),4096):
            coeff=W[start:start+4096].double()@slope
            deriv-=float(p[i,start:start+len(coeff)].double()@coeff)
        deriv+=float(W[ids[i]].double()@slope)
        a=float(attr[i,unit]);assert abs(a-deriv)<.0005*max(1.,abs(a)),(a,deriv)
        checks.append(dict(case=out[i]['case_id'],unit=unit,analytic=a,independent=deriv))
    save(OUT/f'{split}-derivative-check.json',checks)
    print(f'{split}: {len(rows)}/{n}, elapsed {time.monotonic()-started:.1f}s, native score gates {sum(r["native_valid"] for r in out)}/{n}',flush=True)
