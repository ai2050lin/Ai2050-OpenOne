"""CPU forecasts using explicit input boundaries. Held labels are passed only to diagnostics and evaluation."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from flower_before_write import COMM,FLOWER,OUT,ROOT,file_sha,lines,read,save
from colour_unit_community import write_lines
from colour_community_fields import MODEL,bits

def source_data(keys,h):
    def gather(folder,names,fields,trim=''):
        store={}
        for name in names:
            with np.load(folder/name,allow_pickle=False) as z:
                cols=[z[f] for f in fields]
                for j,k in enumerate(z['ids'].tolist()):
                    if trim and not k.startswith(trim): continue
                    k=k[len(trim):]
                    assert k not in store
                    store[k]=[v[j] for v in cols]
        assert set(store)==set(keys)
        return [np.stack([store[k][j] for k in keys]) for j in range(len(fields))]
    x,a,y=gather(ROOT/h['source_work'],h['raw'],['post','a','y'])
    verify_a,verify_y,s=gather(COMM,['discovery-fields.npz','holdout-fields.npz'],['a','y','attr'],'flower/')
    assert np.array_equal(a,verify_a) and np.array_equal(y,verify_y)
    before,after=gather(FLOWER,sorted(p.name for p in FLOWER.glob('full-vocabulary-*.npz')),['before','after'])
    return x,a,y,s,before,after

def fit_predict(train,held,pre_z,pre_id,train_final_z,train_a,train_s,family):
    # Only training outcomes and pre-write held inputs cross this boundary.
    bar_a=[];bar_s=[];scale=[];choice=[];pools=[]
    for i in held:
        selected=np.flatnonzero(pre_id[train]==pre_id[i])
        fallback=len(set(family[train[selected]]))<4
        if fallback: selected=np.arange(len(train))
        bar_a.append(train_a[selected].mean(0,dtype=np.float64).astype('f4'))
        bar_s.append(train_s[selected].mean(0,dtype=np.float64).astype('f4'))
        scale.append(float(np.sqrt(np.mean(train_s[selected].astype('f8')**2,axis=1)).mean()))
        top=np.argsort(-pre_z[i],kind='stable')[:4]
        delta=(train_final_z[np.ix_(selected,top)]-pre_z[np.ix_(train[selected],top)]).mean(0,dtype=np.float64)
        rev=pre_z[i,top]+delta
        choice.append(int(min(top[rev==rev.max()])))
        pools.append(dict(global_fallback=fallback,indices=train[selected].tolist(),top4=top.tolist(),delta=delta.tolist()))
    return np.array(bar_a),np.array(bar_s),np.array(scale),np.array(choice),pools

def gradients(x,z,targets,W,gamma,down,eps,k,mean_w=None):
    x=torch.from_numpy(x)
    if k:
        # Stable tie-breaking matters at the selected cut-off.
        alts=torch.from_numpy(np.stack([np.argsort(-row,kind='stable')[:k+1] for row in z]))
        ids=torch.tensor([[int(t)]+[int(j) for j in alt.tolist() if j!=t][:k] for t,alt in zip(targets,alts)])
        probs=torch.from_numpy(z).gather(1,ids).softmax(1)
        mean_w=(probs[:,:,None]*W[ids].float()).sum(1)
    b=(W[torch.from_numpy(targets)].float()-mean_w)*gamma
    r=(x.square().mean(1,keepdim=True)+eps).sqrt()
    return ((b/r-x*(x*b).mean(1,keepdim=True)/r.pow(3))@down).numpy()

def metrics(truth,guess,scale):
    error=guess.astype('f8')-truth.astype('f8')
    ii=np.arange(len(truth));worst=np.abs(error).argmax(1);strong=np.abs(truth).argmax(1)
    loss=np.sqrt((error**2).mean(1))
    norm=np.linalg.norm(truth.astype('f8'),axis=1)*np.linalg.norm(guess.astype('f8'),axis=1)
    cos=np.divide((truth.astype('f8')*guess).sum(1),norm,out=np.zeros(len(truth)),where=norm>0)
    return [dict(rmse=float(loss[i]),normalized=float(loss[i]/scale[i]),cosine=float(cos[i]) if norm[i]>0 else None,
        strong_sign=bool(np.sign(guess[i,strong[i]])==np.sign(truth[i,strong[i]])),
        worst_unit=int(worst[i]),worst_actual=float(truth[i,worst[i]]),worst_forecast=float(guess[i,worst[i]])) for i in ii]

def evaluate(rows):
    fam=sorted({r['family'] for r in rows})
    rng=np.random.default_rng(3232);boot=rng.integers(len(fam),size=(10000,len(fam)))
    def family_vals(values):
        return np.array([np.mean([v for r,v in zip(rows,values) if r['family']==f]) for f in fam])
    def part(mask):
        selected=[r for r in rows if mask(r)]
        return dict(n=len(selected),families=len({r['family'] for r in selected}),
             raw_hits=sum(r['pre']==r['actual'] for r in selected),learned_hits=sum(r['learned']==r['actual'] for r in selected),
             metrics={m:dict(rmse=float(np.mean([r['scores'][m]['rmse'] for r in selected])),
                 normalized=float(np.mean([r['scores'][m]['normalized'] for r in selected])),
                 cosine=float(np.mean([r['scores'][m]['cosine'] for r in selected])) if m!='zero' else None,
                 strong_sign=float(np.mean([r['scores'][m]['strong_sign'] for r in selected]))) for m in rows[0]['scores']} if selected else {})
    groups={k:part(mask) for k,mask in [('all',lambda r:True),('stable',lambda r:r['pre']==r['actual']),
        ('changed',lambda r:r['pre']!=r['actual']),('unique_change',lambda r:r['pre']!=r['actual'] and r['unique']),
        ('tie',lambda r:not r['unique']),('wrong_colour',lambda r:r['reference_error'])]}
    for frame in (0,1):
        groups[f'frame{frame}']=part(lambda r:r['frame']==frame)
        groups[f'flip{frame}']=part(lambda r:r['frame']==frame and r['unique'] and r['pre']!=r['actual'])
    full=family_vals([r['scores']['full']['rmse'] for r in rows]);comparisons={}
    for name in ['mean','zero','one']:
        base=family_vals([r['scores'][name]['rmse'] for r in rows]);d=base-full
        comparisons[name]=dict(reduction=float(d.mean()/base.mean()),lower=float(np.quantile(d[boot].mean(1),.05/3)))
    d=family_vals([int(r['learned']==r['actual'])-int(r['pre']==r['actual']) for r in rows])
    lower=float(np.quantile(d[boot].mean(1),.05))
    return dict(groups=groups,comparisons=comparisons,eligible_families=len(fam),choice_lower=lower,
        attribution_gate=bool(len(fam)>=20 and all(v['reduction']>=.1 and v['lower']>0 for v in comparisons.values())
              and all(groups[f'frame{f}']['metrics']['full']['rmse']<groups[f'frame{f}']['metrics']['mean']['rmse'] for f in (0,1))),
        winner_gate=bool(lower>0 and all(groups[f'frame{f}']['learned_hits']>groups[f'frame{f}']['raw_hits'] for f in (0,1))),
        flip_capacity=all(groups[f'flip{f}']['families']>=8 for f in (0,1)))

@torch.no_grad()
def run(plan):
    from shared.dist_protocol.natural_register_runner import snapshot
    print('1/4 核对开放花名原场与模型参数，CPU',flush=True)
    assert snapshot(MODEL)==plan['acquisition']['model_snapshot']
    h=read(OUT/'history.json')
    qs=lines(OUT/'questions.jsonl'); keys=[q['case_id'] for q in qs]
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256']
    raw_x,raw_a,raw_y,truth,raw_z,raw_final=source_data(keys,h)
    x=bits(raw_x);a=bits(raw_a);z=bits(raw_z);final_z=bits(raw_final)
    pre=z.argmax(1);actual=final_z.argmax(1)
    rr={r['case_id']:r for r in lines(FLOWER/'case_results.jsonl')}
    assert all(int(pre[i])==rr[k]['first'] and int(actual[i])==rr[k]['generated_ids'][0] for i,k in enumerate(keys))
    families=np.array([q['family_id'] for q in qs]);frame=np.array([int(q['frame']) for q in qs])
    fold=np.array([plan['analysis']['selection']['folds'][f] for f in families])
    mean_a=np.zeros_like(a);mean_s=np.zeros_like(truth);scale=np.zeros(len(keys));learned=np.zeros_like(pre);pools={}
    for group in (0,1):
        for wording in (0,1):
            held=np.flatnonzero((fold==group)&(frame==wording));train=np.flatnonzero((fold!=group)&(frame!=wording))
            assert not set(families[train])&set(families[held])
            ma,ms,sc,ch,meta=fit_predict(train,held,z,pre,final_z[train],a[train],truth[train],families)
            mean_a[held],mean_s[held],scale[held],learned[held]=ma,ms,sc,ch
            pools.update({int(i):m for i,m in zip(held,meta)})
    print('2/4 四个家族与问法隔离的拟合完成，计算写入前读出',flush=True)
    weights=read(MODEL/'model.safetensors.index.json')['weight_map']
    def weight(name):
        with safe_open(MODEL/weights[name],framework='pt',device='cpu') as f:return f.get_tensor(name)
    torch.set_num_threads(8)
    W=weight('lm_head.weight');gamma=weight('model.norm.weight').float();down=weight('model.layers.39.mlp.down_proj.weight').float()
    eps=read(MODEL/'config.json')['rms_norm_eps']
    probs=torch.from_numpy(z).softmax(1);mean_w=torch.zeros_like(torch.from_numpy(x))
    for start in range(0,len(W),4096):
        w=W[start:start+4096].float()
        mean_w+=probs[:,start:start+len(w)]@w
    def grad(t,k=None):return gradients(x,z,t,W,gamma,down,eps,k,mean_w)
    full=grad(pre);chosen=grad(learned);oracle=grad(actual)
    estimates=dict(zero=np.zeros_like(a),mean=mean_s,one=mean_a*grad(pre,1),four=mean_a*grad(pre,4),
        sixteen=mean_a*grad(pre,16),full=mean_a*full,learned=mean_a*chosen,
        measured_A=a*full,known_target=mean_a*oracle,known_and_A=a*oracle)
    # Data for a portable replay and a direct independent numerical check.
    np.savez_compressed(OUT/'native.npz',ids=keys,x=raw_x,a=raw_a,y=raw_y,attr=truth)
    np.savez_compressed(OUT/'forecasts.npz',ids=keys,**{k:v for k,v in estimates.items() if k!='zero'})
    np.savez_compressed(OUT/'fit.npz',ids=keys,mean_a=mean_a,scale=scale)
    print('3/4 原值与预测向量保存，计算绝对误差与家族区间',flush=True)
    scores={k:metrics(truth,v,scale) for k,v in estimates.items()}
    rows=[]
    for i,q in enumerate(qs):
        r=rr[keys[i]];p=pools[i]
        rows.append(dict(case_id=keys[i],name=q['noun'],family=q['family_id'],frame=int(frame[i]),fold=int(fold[i]),
            prompt=q['prompt'],input_ids=q['input_ids'],position=len(q['input_ids'])-1,input_token=q['input_ids'][-1],
            span=q['regions'][0]+q['regions'][1],pre=int(pre[i]),learned=int(learned[i]),actual=int(actual[i]),word=r['token_text'][1],
            before_word=r['token_text'][0],output=r['output'],expected=q['expected'],unique=r['unique_endpoints'],
            ties_before=r['ties_before'],ties_after=r['ties_after'],reference_error=r['word']!=q['expected'],
            training_ids=[keys[j] for j in p['indices']],fallback=p['global_fallback'],top4=p['top4'],learned_shifts=p['delta'],
            scores={k:v[i] for k,v in scores.items()}))
    write_lines(OUT/'case_results.jsonl',rows)
    result=evaluate(rows)
    save(OUT/'conclusion.json',result)
    print('4/4 完成',result['attribution_gate'],result['winner_gate'],result['flip_capacity'],flush=True)
