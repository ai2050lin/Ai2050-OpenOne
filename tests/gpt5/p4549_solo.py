"""Offline: independent, single-name identity contrast and isolated attention-head bilinear predictions."""
import p4549_base
from p4549_rank import *
from p4549_material import tri
from p4541_trace import checked_states
from safetensors import safe_open
ROOT31=BASE/'p4531/capture/local'
def sets49(mat):
    n=np.array([r['key']=='same'for r in mat])
    a=np.array([r['plain']for r in mat])
    return dict(all=np.ones(len(mat),bool),different=~n,same=n,plain=a,plainSame=a&n)
def group49(rows):
    return group([x['family']for x in rows],[x['genus']for x in rows])
def meta49(rows):
    return dict(n=len(rows),genera=len(set(v['genus']for v in rows)),families=len(set(v['family']for v in rows)))
def score49(x):
    return .5+.5*np.sign(np.where(np.abs(x)<1.e-11,0,x))
def summary49(row,agg,measure):
    n=len(next(iter(measure.values())))
    v=agg([np.ones(n),*measure.values()])
    for j,k in enumerate(measure,1):bounds(row,k,v[:,j]/v[:,0])
    return row
def unit(x):
    return x/np.sqrt(sq(x)+1e-30)[...,None]
def test(x,ids):
    # x[question, dimension]. One question at a time; no list or label in hidden states.
    values=unit(x);out=[]
    for idx in np.array_split(ids,12):
        a=values[idx[:,0]]-values[idx[:,1]]
        # [pair, register, template, hidden]
        out.append(np.einsum('pid,pjd->pij',unit(a[:,0]),unit(a[:,1])))
    return np.concatenate(out)
def isolated(mat,idx,x,heads,l,slots,snapshot):
    from safetensors import safe_open
    import torch
    cfg=read(MODEL/'config.json');eps=cfg['rms_norm_eps'];base=cfg['rope_theta']
    wm=read(MODEL/'model.safetensors.index.json')['weight_map']
    key='model.layers.'+str(l)+'.'
    shard=wm[key+'input_layernorm.weight']
    checked=set()
    def rms(x):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)
    def angle(d,k):
        cos=np.cos(d[:,None]*base**(-np.arange(64)/64))[:,None,:]
        sin=np.sin(d[:,None]*base**(-np.arange(64)/64))[:,None,:]
        p,q=np.split(k,2,axis=-1)
        return np.concatenate([p*cos-q*sin,q*cos+p*sin],-1)
    out={}
    u,inv=np.unique(idx,return_inverse=True)
    with torch.inference_mode():
        def param(name):
            a=key+name+'.weight'
            file=wm[a]
            if file not in checked:
                require(sha(MODEL/file)==snapshot['hashes'][file],'weights')
                checked.add(file)
            with safe_open(MODEL/file,framework='pt',device='cpu') as sf:
                return sf.get_tensor(a).float().numpy().astype(float)
        a=rms(x[u])*param('input_layernorm')
        def project(t,h):
            w=param('self_attn.'+t+'_proj')[128*h:128*(h+1)]
            return rms(a@w.T)*param('self_attn.'+t+'_norm')
        for j,(b,h,s) in enumerate(heads):
            if b!=l:continue
            require(s==0,'cue site')
            q=project('q',h)[inv];k=project('k',h//5)[inv]
            q=q[:,0]-q[:,1];k=k[:,0]-k[:,1]
            values=[]
            for r in range(2):
                off=slots[:,r]
                t1=angle(off[:,1]-1-off[:,5],k[:,r])
                t2=angle(off[:,3]-1-off[:,5],k[:,r])
                values.append(((t1+t2)*q[:,1-r]).sum(-1)/(4*np.sqrt(128)))
            out[j]=np.stack(values,1)
    return out
def run(d,store):
    here=time.monotonic()
    def log(i):
        e=time.monotonic()-here
        s=f'{now()} single {i}/41 elapsed_s={e:.2f} ETA_s={e*(41-i)/max(1,i):.2f}'
        print(s,flush=True)
        if store:
            with (d/'output.log').open('a',encoding='utf8') as f:print(s,file=f)
    log(0)
    q=meta()[1];data=cases()
    roster=data['dev']['items']+data['eval']['items'];nd=len(data['dev']['items']);n=len(roster)
    ids=np.array([v['ids'] for v in roster])
    slots=np.concatenate([np.array([r['pos']for r in data[k]['rows'][:8*len(data[k]['items'])]]).reshape(-1,2,4,8)[:,:,0] for k in ['dev','eval']])
    origin=np.load(source(4531,'material','panel.npz'))['origin']
    checks=checked_states();heads=read(D/'freeze/local/freeze.json')['heads']
    pick=heads['early']+heads['ctrl']
    cut=np.cumsum([0]+[row['pos'][0]-row['start']+1 for row in q])
    snapshot=read(D/'discover/offline_plan.json')['snapshot']
    # Global lexical baselines. Average string overlap contrast; exact tie = .5.
    def jac(a,b):return len(a&b)/max(len(a|b),1)
    lex=[]
    for z in roster:
        a,b=z['names']
        lex.append([jac(tri(a[0]),tri(a[1]))+jac(tri(b[0]),tri(b[1]))-jac(tri(a[0]),tri(b[1]))-jac(tri(b[0]),tri(a[1])),
                    (len(a[0])-len(b[0]))*(len(a[1])-len(b[1]))])
    packed={};bilinear={}
    for l in range(41):
        raw=engine.fetch30(origin,l)
        require(hashlib.sha256(raw.tobytes()).hexdigest()==checks[l],'state '+str(l))
        x=unpack(raw[:,0]);del raw
        packed['hs'+str(l)]=test(x,ids)
        if l in (0,12,20):
            f=ROOT31/f'span{l}.npy'
            require(sha(f)==read(ROOT31/'index.json')['files'][f.name]and f.stat().st_size==128+cut[-1]*10240,'span')
            span=np.memmap(f,mode='r',offset=128,shape=(cut[-1],5120),dtype='<u2')
            require(np.array_equal(unpack(span[cut[1:]-1]),x),'end')
            arr=np.empty_like(x)
            for j in range(0,len(x),256):
                bound=cut[j:j+257]
                z=unpack(span[bound[0]:bound[-1]])
                arr[j:j+256]=np.add.reduceat(z,bound[:-1]-bound[0],axis=0)/np.diff(bound)[:,None]
            packed['mean'+str(l)]=test(arr,ids);del arr,span
        if l in set(h[0] for h in pick):
            bilinear.update(isolated(roster,ids,x,pick,l,slots,snapshot))
        if l%5==4 or l==40:log(l+1)
    require(len(bilinear)==16,'heads')
    terms=np.stack([bilinear[i]for i in range(16)],1)
    pack(d,'single.npz',dict(**packed,bilinear=terms,lex=np.array(lex),ids=ids),store)
    eval0=roster[nd:]
    w=uniform(roster[:nd])
    def perf(a):return score49(a).mean((1,2))
    best=max(range(1,25),key=lambda h:w@perf(packed['hs'+str(h)][:nd]))
    rows=[]
    for tag,mask in sets49(eval0).items():
        use=np.flatnonzero(mask)+nd;batch=[roster[j]for j in use];agg=group49(batch)
        base=dict(tag=tag,**meta49(batch))
        for name,a in packed.items():
            v=a[use];sign=score49(v)
            calc0=dict(rate=perf(v),all4=(sign==1).all((1,2)),none=(sign==0).all((1,2)),mean=v.mean((1,2)),np2=sign[:,0,0],pn4=sign[:,1,1],toEnd=perf(v)-perf(packed['hs0'][use]),toEmbed=perf(v)-perf(packed['mean0'][use]))
            rows.append(summary49(dict(**base,kind=name),agg,calc0))
    check41(d,'trajectory.csv',rows,store)
    result=[]
    for tag,mask in sets49(eval0).items():
        use=np.flatnonzero(mask)+nd;batch=[roster[j]for j in use];agg=group49(batch)
        for r in range(2):
            h=terms[use,:,: ,r]
            own=score49(h[:,:8].mean(1));ctrl=score49(h[:,8:].mean(1))
            a=perf(packed['hs'+str(best)][use])
            result.append(summary49(dict(tag=tag,reg=r,devLayer=best,**meta49(batch)),agg,dict(rate=own.mean(1),vsCtrl=(own-ctrl).mean(1),both=(own==1).all(1),residual=a,vsTri=a-score49(np.array(lex)[use,0]),vsLength=a-score49(np.array(lex)[use,1]))))
    check41(d,'isolated.csv',result,store)
    print('chosen',best,flush=True)
if __name__=='__main__':
    spec=dict(scope=SPEC49['scope'],plan='Before list evaluation scores: reuse P4531 single-name 41 hs at name last, mean spans 0,12,20. Paired cosine of species differences of unit rows across names in four NP2/PN4 combinations. Score sign with ties half. Choose one layer in 1..24 on original 144 dev, across templates, compare held roster with equal-genus boot 4000 family seed 4540, no tuning. Require lower>.5 and paired improvement lower>0 vs hs0, mean0, trigram and length on all and same-color for promotion; report four-way stability, zero-trigram controls. Compute fixed early heads isolated terminal QK from old states and weights with list RoPE distances. Terminal proxies omit nonfinal tokens, query and list context; do not claim exact native prediction. No model forward. No identity claim from assignment only.')
    calc(protocol('single',spec,['material','rank','solo'],['roster','freeze']),run)
