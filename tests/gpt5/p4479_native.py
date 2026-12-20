"""Native score check after continuous readout fell short; no stimulus generation or training."""
import p4479_cross as x
from p4479_cross import (joint,old,flow,gpu,I,ARMS,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,
    check_write,file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,total)
ROOT=BASE/'native';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='03f0cc9918de2c5796560e1d38866bf9eecd78452079b401fb728512ecab8475'
NAMES=['H','HZ','column','rolled','post','opposite']
RULE=('Precision followup only. Do not change continuous gate or reinterpret that failed lens. Frozen P4477 H,HZ '
 'terminal states and measured z changes. Replay real BF16 final norm + LM head at original chunk 64; require '
 'bitwise same first 15 fields both arms. Compare native score deltas to frozen transfer regression and to '
 'H final state plus BF16-rounded dz times original Wdown column or rolled 1 or opposite, or observed hs35 '
 'delta. No downstream dynamics in approximation. R>.50, positive family lower for gain over rolled, +.05 '
 'above vectorWhite with positive lower to claim extra; compare column vs its own white component. Exact score '
 'parity required independent of performance. Primary prior diff group, all exposed old data. GPU 12GiB free '
 'RAM9GiB disk1GiB budget 900s. 4000 family resamples. No new linguistic trials.')
def design():
    q=p.data()
    pl,_,s=make(__file__,'native','P4479 用原生 BF16 读出核对末态舍入及 9998 下投影列',
       '旧差分读出未过精度门，复原原生量化和原始批宽可消除基线误差。',
       '复用原生末态、旧预报和真实下投影列，重放输出，比较错位、反向和实际 B34 输出差。',
       RULE,q,dict(seed=4440,parent=REF,order=NAMES),pred.EXTRA+['p4479_predict.py','p4479_cuda.py','p4479_causal.py',
       'p4479_joint.py','p4476_readout.py','p4479_cross.py'],True,[34,35,40],'Read stored hidden states; run real final norm and untied lm_head only.')
    pl['acquisition']['capture']['readouts']=['answer']
    validate_plan(pl);return pl,q,s
def prior():
    need(file_sha(BASE/'verification_cross.json')==REF,'receipt')
    for m in [x,old]:b.prior(m)
def run(q,s):
    t,orig,log=base.n.runner(D,900,12);t.backends.cuda.matmul.allow_tf32=False
    from safetensors import safe_open
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    cfg=read(parent.MDL/'config.json')
    names=['model.norm.weight','lm_head.weight']
    index=read(parent.MDL/'model.safetensors.index.json')['weight_map']
    path=index[names[0]]
    for k in [path,'config.json','model.safetensors.index.json']:
        need(file_sha(parent.MDL/k)==q['snapshot']['hashes'][k],'shard')
    need(not cfg['tie_word_embeddings'] and index[names[1]]==path,'head path')
    class Network:
        hues=q['design']['choices']
        def logits(self,h):return t.nn.functional.linear(self.norm(h),self.W)
    with t.inference_mode():
        net=Network();net.norm=Qwen3RMSNorm(cfg['hidden_size'],eps=cfg['rms_norm_eps']).eval()
        with safe_open(parent.MDL/path,framework='pt',device='cpu') as f:
            net.norm.weight=t.nn.Parameter(f.get_tensor(names[0]).cuda(),requires_grad=False)
            net.W=f.get_tensor(names[1]).cuda()
        need(net.W.dtype==net.norm.weight.dtype==t.bfloat16,'dtype')
        log('weights',1,3)
        def bf(a):return t.from_numpy(np.array(a)).view(t.bfloat16).cuda()
        def state(l,k):return bf(np.load(old.D/f'last{l}.npy',mmap_mode='r')[:,old.I[k]])
        left,right=state(40,'H'),state(40,'HZ')
        d=bf(np.load(n.D/'main_address.npz')['down']).float()
        dz=t.from_numpy(np.load(x.D/'forecast.npz')['dz']).float().cuda()
        move=dz[:,None]*d[None]
        delta=state(35,'HZ').float()-state(35,'H').float()
        add=lambda u:(left.float()+u).to(left.dtype)
        stack=t.stack([left,right,add(move),add(move.roll(1,-1)),add(delta),add(-move)],1)
        log('column',2,3)
        np.save(D/'scores.npy',base.util.logits(t,net,stack));log('done',3,3)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw=np.load(D/'scores.npy');oldscore=np.load(old.D/'scores.npy')
    for i,k in enumerate(NAMES[:2]):need(np.array_equal(raw[:,i,:15],oldscore[:,old.I[k],:15]),'native parity')
    value=center(raw);actual=value[:,1]-value[:,0];den=total(actual)
    y={k:value[:,i]-value[:,0] for i,k in enumerate(NAMES)}
    y['columnWhite']=x.lens.project_white(y['column'])
    f=np.load(x.D/'forecast.npz')
    y.update({k:f[k] for k in ['vector','vectorWhite','meanWhite','ahead','replay']})
    rows=q['cases'];fam=np.array([v['family'] for v in rows])
    same=np.array([v['panel']=='same' for v in rows]);stats=[];output={};tab=[]
    for tag,m in [('diff',~same),('same',same)]:
        ratio=lambda a:old.ratio(a[m],den[m],fam[m])
        err={k:total(actual-v) for k,v in y.items()}
        res=output[tag]={}
        for k,e in err.items():
            a=ratio(den-e);w=ratio(err['vectorWhite']-e);z=ratio(err['rolled']-e);j=ratio(err['columnWhite']-e)
            v=dict(group=tag,method=k,n=int(m.sum()),R=a[0],lo=a[1],hi=a[2],gain=w[0],lower=w[1],upper=w[2],
                vsroll=z[0],rolllow=z[1],ownwhite=j[0],ownlow=j[1])
            stats.append(v);res[k]=v
        col=res['column']
        res['pass']=bool(col['R']>.5 and col['rolllow']>0 and col['gain']>=.05 and col['lower']>0)
    for i,u in enumerate(rows):
        tab.append(dict(id=u['case_id'],taxon=u['taxon'],panel=u['panel'],true=actual[i].tolist(),
            estimate=y['column'][i].tolist(),natural=int(raw[i,0,11]),restored=int(raw[i,1,11])))
    return output,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,1)
