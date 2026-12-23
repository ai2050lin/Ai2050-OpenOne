"""Forward-free predictor. Re-use one-name spans with true Wq,Wk rows and new relative positions."""
from p4550_base import *
from p4549_measure import selection,kinds
from safetensors import safe_open
from scipy.special import logsumexp
def run(d,store):
    start=time.monotonic()
    a=cases()['eval'];items=a['items'];n=len(items)
    plan=read(SRC49/'test/offline_plan.json')
    cfg=read(MODEL/'config.json')
    eps=cfg['rms_norm_eps'];base=cfg['rope_theta']
    head=read(SRC49/'freeze/local/freeze.json')['heads']
    pick=head['early']+head['ctrl']
    wm=read(MODEL/'model.safetensors.index.json')['weight_map'];checked=set()
    def param(l,key,h=None):
        key='model.layers.'+str(l)+'.'+key+'.weight';file=wm[key]
        if file not in checked:
            require(sha(MODEL/file)==plan['snapshot']['hashes'][file],'shard')
            checked.add(file)
        with safe_open(MODEL/file,framework='pt',device='cpu') as sf:
            v=sf.get_slice(key)[128*h:128*(h+1)]if h is not None else sf.get_tensor(key)
            return v.float().numpy().copy()
    W={}
    for l,h,s in pick:
        W[l,h]=(param(l,'input_layernorm'),param(l,'self_attn.q_proj',h),param(l,'self_attn.k_proj',h//5),
            param(l,'self_attn.q_norm'),param(l,'self_attn.k_norm'))
    _,docs,pool=meta()
    cut=np.cumsum([0]+[z['pos'][0]-z['start']+1 for z in docs])
    ids=np.array([z['ids']for z in items]);pos=np.array([v['pos']for v in a['rows'][:8*n]])
    N=n*8;j=np.arange(N);r=j//4%2;o=j//2%2;t=j%2
    qids=ids[j//8,t,1-r];index=ids[(j//8)[:,None],o[:,None]^[0,1],r[:,None]]
    starts=pos[:,[0,2]];lens=pos[:,[1,3]]-starts
    require(np.array_equal(np.diff(cut)[index],np.broadcast_to(lens[:,:,None],index.shape))and np.all(np.diff(cut)[qids]==pos[:,6:7]-pos[:,4:5]),'length')
    for i in np.unique(ids[:,:, :,0]):
        for k in range(2):
            a0,b0=docs[i],docs[i+k]
            require(a0['ids'][a0['start']:a0['pos'][0]+1]==b0['ids'][b0['start']:b0['pos'][0]+1],'template token ids')
    piece=np.arange(lens.max())[None,None,:]
    valid=piece<lens[:,:,None]
    rel=starts[:,:,None]+piece-pos[:,5,None,None]
    d0,inv=np.unique(rel,return_inverse=True)
    theta=d0[:,None]*base**(-np.arange(64)/64)
    cs=np.cos(theta).astype('f');sn=np.sin(theta).astype('f')
    # Evaluate only valid rows, with a separate terminal-only estimate at identical offsets.
    row,slot,col=np.nonzero(valid);which=inv.reshape(valid.shape)[valid]
    used=np.unique(np.concatenate([np.arange(cut[i],cut[i+1])for i in np.unique(ids)]))
    qi=np.searchsorted(used,cut[qids+1]-1)
    ki=np.searchsorted(used,cut[index[row,slot]]+col[:,None])
    true=np.load(SRC49/'test/local/field.npz')['heads'][:N]
    actual={name:selection(true,head[name])[0]for name in ['early','ctrl']}
    saved={};rows=[];summary={}
    def rms(x):return x/np.sqrt((x*x).mean(-1,keepdims=True)+eps)
    for step,l in enumerate([0,12,20]):
        path=ROOT31/f'span{l}.npy';require(sha(path)==read(ROOT31/'index.json')['files'][path.name],'span')
        src=np.memmap(path,mode='r',offset=128,shape=(cut[-1],5120),dtype='<u2')
        H=rms(unpack(src[used]).astype('f'))
        preds=[]
        for block,h,s in pick:
            require(s==0,'query site')
            norm,Wq,Wk,nq,nk=W[block,h]
            X=H*norm
            Q=rms(X@Wq.T)*nq;K=rms(X@Wk.T)*nk
            parts=[]
            for template in [0,1]:
                q=Q[qi[:,template]];k=K[ki[:,template]]
                a0,b0=np.split(k,2,-1)
                qa,qb=np.split(q,2,-1)
                sim=np.sum(qa[row]*(a0*cs[which]-b0*sn[which])+qb[row]*(a0*sn[which]+b0*cs[which]),-1)/np.sqrt(128)
                logits=np.full(valid.shape,-np.inf);logits[valid]=sim
                tail=logits[j[:,None],np.arange(2)[None],lens-1]
                pair=np.stack([logsumexp(logits,axis=2),tail],2)
                parts.append(pair[:,0]-pair[:,1])
            preds.append(np.stack(parts,1))
        s=np.stack(preds,1).reshape(n,2,2,2,2,8,2,2)
        saved['hs'+str(l)]=s.astype('f')
        for k,name in enumerate(['early','ctrl']):
            observed=actual[name];dobs=signed(observed)
            for ix,part in enumerate(['full','last']):
                v=s[:,:,:,:,k,:,:,ix].mean(4);odds=v.mean(-1)
                delta=signed(odds);ref=signed(v)
                code=name+part;prior=summary.setdefault(code,delta)
                for row0,m,agg in kinds(items):
                    if row0['group']not in ['all','same','plainSame']:continue
                    for reg in range(2):
                        a0=odds[m,reg];b0=observed[m,reg];u=delta[m,reg];y=dobs[m,reg]
                        def agree(a,b):return score49(a*b)
                        entry=dict(**row0,hs=l,reg=reg,model=name,part=part)
                        vals=dict(slot=score49(a0*[[1,-1],[-1,1]]).mean((1,2)),slotAgree=agree(a0,b0).mean((1,2)),
                           rate=score49(u),natural=score49(y),agree=agree(u,y),gain=agree(u,y)-agree(prior[m,reg],y),
                           frame=agree(ref[m,reg,0],ref[m,reg,1]),beyond=agree(u,y)-score49(y))
                        summary49(entry,agg,vals)
                        ratios(entry,agg,R=(y*y-(u-y)**2,y*y),rawR=((b0*b0-(b0-a0)**2).mean((1,2)),(b0*b0).mean((1,2))))
                        rows.append(entry)
        sec=time.monotonic()-start;msg=f'{now()} hs{l} {step+1}/3 elapsed_s={sec:.1f} ETA_s={sec*(2-step)/(step+1):.1f}'
        print(msg,flush=True)
        if store:
            with (d/'output.log').open('a',encoding='utf8')as f0:print(msg,file=f0)
    check41(d,'predict.csv',rows,store);pack(d,'forecast.npz',saved,store)
if __name__=='__main__':
    spec=dict(SPEC,forecast='CPU algebra only. For 726 congeneric pairs predict natural P4549 cue-terminal odds using isolated P4531 whole spans hs0/12/20 (surrogates including h20 later than two head sites, not a forward chronogram), genuine frozen Q/K parameters, RMS, GQA index and RoPE relative offsets. Across heads and two one-name templates average log ratios full vs terminal keys. Labels and paired answers never predictors. Compare D agreement vs always assigning the named plant, raw and D R against zero baseline and per-slot agreement. Require D R lower>.5 and D agreement advantage lower>0 both registers. All exploratory, no fitting.')
    calc(protocol('predict',spec,['predict'],['identity']),run)
