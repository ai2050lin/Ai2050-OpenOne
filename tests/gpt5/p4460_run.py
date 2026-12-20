"""P4460: from B33 products and original residual to the nine B34 MLP units, no fitted intervention outputs."""
import traceback
import p4459_scale as s
import p4459_compare as g
import p4459_verify as verify
from p4459_compare import (m,a,t,np,src,read,save,need,file_sha,digest,check_write,cap,host,parent,
    f64,margin,color,rms,validate_plan,runtime_identity,GpuLease,PANELS,FRAME,CPU,Path)
from p4459_predict import differential
ROOT=a.BASE/'p4460'
D=ROOT/'local'
PF=ROOT/'preflight.json'
HERE=Path(__file__).resolve().parent
PARENT='cb0db016a7e69437667db5966499dee7b091e6a650ba6bcde5007263cb108142'
NINE=[4422,7339,9171,11355,13385,13449,15287,15391,9998]
RULE=('Exposed prior questions only. Predict effect of swapping all B33 products at final position between '
 'same item, frame and order, then transplanting only nine B34 products. Use baseline B34 post-attention '
 'residual and B33 native difference times B33 down columns, freeze B34 attention; recompute RMSNorm, '
 'only 9 up and SiLU rows using unrounded weight products. Use only unperturbed last natural RMS and logits '
 'for colour prediction. Do not read any post-intervention state as input. Compare frozen B34 RMS, only up, '
 'only gate, 9998 only, directly using other part natural B34 product, discovery position mean B33 treatment, '
 'zero and a retrospective oracle of true z. '
 'Require every long form >=10 D pairs/order, relative pooled z error <=.20, D error <=.5 of zero, '
 'at least 10 percent D gain on both mean and other-part proxy, 57 same-white paired M shift RMSE <=.75 '
 'of zero. Show widest M errors, stable-only pairs, all coordinates. Select B33 using 24 other names only: '
 'first and top32 by RMS of individual native direct changes of colour scores via derivative of the 9 '
 'products with scale held fixed, across 11 centered mean-token logits. Compare top32 by write norm times '
 'activation contrast, shared units allowed. Seal predictions of real up-only, gate-only, and B33 single, '
 'group, size, and remaining complement interventions before running them. CPU cap 900s, disk 2GiB, '
 'free RAM 8GiB. No registration or upload.')

def verify_data():
    need(file_sha(s.ROOT/'verification.json')==PARENT,'P4459 proof')
    need(read(s.ROOT/'verification.json')['runs']==[verify.manifest(i) for i in [m,g.c,verify.h,g,s]],'inventory')
    m.verify()

def design():
    p,q,sel=s.design()
    need(file_sha(s.ROOT/'verification.json')==PARENT and sel['shared']==NINE,'frozen nine')
    scripts=p['analysis']['selection']['scripts'].copy()
    for f in [Path(__file__).resolve(),HERE/'p4460_score.py',Path(verify.__file__).resolve()]:
        scripts[f.name]=file_sha(f)
    p.update(title='P4460 从 B33 原生乘积预测 B34 九项、白色干扰和异色效应',
        objective='不输入处理后的九项，检验跨层直接连接。',principle='原始激活和参数相乘，比较上投影、门控、原幅和发现组均值。',
        hypothesis='省去注意力重算仍能在四个长模板预测九项乘积与颜色变化。',
        alternatives='注意力补偿、共享部位偏好、其他单元、幅度与最终读出。',criteria=RULE,
        analysis=dict(method_version='p4460-direct-v1',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
          selection=dict(parent=PARENT,targets=NINE,scripts=scripts,environment=digest(runtime_identity())),
          required_artifact_roles=['case_results']))
    validate_plan(p)
    return p,q

def silu(x):
    return x/(1+np.exp(-x))

def inv(r):
    return 1/np.sqrt(np.mean(r*r,axis=1,keepdims=True)+1e-6)

def inputs(folder):
    with np.load(folder/'natural_b33.npz') as z,np.load(folder/'natural_b34.npz') as y:
        v=f64(z['product'][0])
        p=f64(y['post'][0])
        feat={k:f64(y[k][0][:,NINE]) for k in ['product','up','gate']}
    return dict(x=v,r=p,scale=1/s.s40(folder),**feat)

def weights(q):
    from safetensors import safe_open
    import torch
    md=parent.MDL
    index=read(md/'model.safetensors.index.json')['weight_map']
    need(file_sha(md/'model.safetensors.index.json')==q['snapshot']['hashes']['model.safetensors.index.json'],'index')
    shards={}
    def take(name,subset=False):
        shard=index['model.layers.'+name+'.weight']
        if shard not in shards:
            shards[shard]=file_sha(md/shard)
            need(shards[shard]==q['snapshot']['hashes'][shard],'source')
        with safe_open(str(md/shard),framework='pt',device='cpu') as f:
            key='model.layers.'+name+'.weight'
            v=torch.cat([f.get_slice(key)[i:i+1] for i in NINE]) if subset else f.get_tensor(key)
            need(v.dtype==torch.bfloat16,'dtype')
            return v.double().numpy()
    down=take('33.mlp.down_proj').T
    gamma=take('34.post_attention_layernorm')
    wu=take('34.mlp.up_proj',True)*gamma
    wg=take('34.mlp.gate_proj',True)*gamma
    with np.load(CPU/'basis.npz') as f:
        axis=f['axis'][NINE]
        coeff=f['coeff'][NINE]/read(CPU/'selection.json')['scale']
    return down,dict(wu=wu,wg=wg,cu=down@wu.T,cg=down@wg.T,axis=axis-axis.mean(1,keepdims=True),
           coeff=coeff,norm=np.linalg.norm(down,axis=1)),shards

def dx(x):
    return x[np.arange(len(x))^1]-x

def select(train,w):
    x=dx(train['x'])
    scale=inv(train['r'])
    u=(train['r']@w['wu'].T)*scale
    h=(train['r']@w['wg'].T)*scale
    sig=1/(1+np.exp(-h))
    l=silu(h)
    r=u*sig*(1+h*(1-sig))
    power=[]
    for start in range(0,x.shape[1],256):
        sl=slice(start,start+256)
        nac=(w['cu'][sl][None]*l[:,None,:]+w['cg'][sl][None]*r[:,None,:])
        direct=(nac@w['axis'])*(x[:,sl]*scale*train['scale'][:,None])[:,:,None]
        power.extend(np.sqrt((direct**2).mean(axis=(0,2))))
    size=np.sqrt((x*x).mean(0))*w['norm']
    top=np.argsort(-np.asarray(power),kind='stable')[:32].tolist()
    rank=np.argsort(-size,kind='stable')[:32].tolist()
    # 24 discovery names x two old forms, separated by order and part.
    means=x.reshape(-1,4,x.shape[1]).mean(0)
    return dict(one=top[:1],top=top,size=rank),dict(power=np.asarray(power),magnitude=size,means=means)

def predict(data,w,down,sel):
    x=data['x']
    change=dx(x)
    r=data['r']
    sc=inv(r)
    u=r@w['wu'].T
    h=r@w['wg'].T
    before=u*sc
    gate=silu(h*sc)
    dz={}
    def compute(key,d,cols,denom):
        up=(u+d@w['cu'][cols])*denom
        g=silu((h+d@w['cg'][cols])*denom)
        dz[key]=up*g-before*gate
        if key=='full':
            dz['up']=(up-before)*gate
            dz['gate']=before*(g-gate)
            dz['linear']=(d@w['cu'])*sc*gate+before*(silu((h+d@w['cg'])*sc)-gate)
            return up,g
    total=change@down
    up,g=compute('full',change,slice(None),inv(r+total))
    compute('frozen',change,slice(None),sc)
    avg=w['means'][np.arange(len(x))%4]
    compute('mean',avg,slice(None),inv(r+avg@down))
    dz['other']=dx(data['product'])
    dz['zero']=np.zeros_like(up)
    dz['Z']=np.zeros_like(up)
    dz['Z'][:,-1]=dz['full'][:,-1]
    for key,indices in sel.items():
        d=change[:,indices]
        resid=d@down[indices]
        compute(key,d,indices,inv(r+resid))
        if key=='top':
            rest=change.copy()
            rest[:,indices]=0
            compute('rest',rest,slice(None),inv(r+total-resid))
    return dict(base_u=before,base_g=gate,after_u=up,after_g=g,predicted_write=total,
                **{'dz_'+k:v for k,v in dz.items()})

def build(q,first):
    down,w,shards=weights(q)
    train=inputs(m.SOURCE)
    sel,rank=select(train,w)
    w.update(rank)
    info=dict(groups=sel,shards=shards,nine=NINE)
    if first:
        save(D/'groups.json',info)
        np.savez(D/'weights.npz',**w)
        src.write_csv(D/'ranking.csv',[dict(unit=int(i),score=w['power'][i],size=w['magnitude'][i]) for i in np.argsort(-w['power'],kind='stable')])
    need(info==read(D/'groups.json'),'group')
    with np.load(D/'weights.npz') as f:need(all(np.array_equal(f[k],v) for k,v in w.items()),'coefficients')
    results=[]
    for name,path,n in PANELS:
        need(min(parent.ram())>4*2**30,'budget')
        data=inputs(path)
        result=predict(data,w,down,sel)
        del data['x']
        results.append(dict(**data,**result))
    del down
    out={key:np.concatenate([a[key] for a in results]) for key in results[0]}
    if first:np.savez(D/'predictions.npz',**out)
    with np.load(D/'predictions.npz') as f:need(all(np.array_equal(v,f[k]) for k,v in out.items()),'forecast')
    return out,w

def main(args):
    import p4460_score as sc
    check_write(ROOT,2*2**30)
    p,q=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    verify_data()
    need(min(parent.ram())>8*2**30,'RAM')
    def compute(first):
        data,w=build(q,first)
        host.write(D,*sc.original(q,data,w),first=first)
    if args.action=='local':
        D.mkdir()
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            compute(True)
            need(design()[0]==p,'plan')
            idx['state']='completed'
        except BaseException:
            idx['error']=traceback.format_exc()
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'files')
    if args.action=='verify':compute(False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
