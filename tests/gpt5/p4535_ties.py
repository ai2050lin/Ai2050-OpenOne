"""Resolve ALL exact max ties on cached BF16 answer states. No new prompt or hidden-state inference."""
import hashlib
import p4524_base
from p4535_words import *
Z35=R35/'ties'
TIES35=dict(reason='Post hoc. A tied delimiter pair can be two closures of the same color. Prior two-score archive cannot rule out 3+ winners. Exact BF16 output projection only for tied steps, no transformer blocks, no new generation or tuning. Recover every tied max in 151936 vocabulary, Qwen3-14B local CUDA single stream <=600s, 256MiB disk. All exposed P4534 first-step ties, discovery follow-up ties only, frozen scores incl IDs, group logits and margins columns 0:15 must replay bitwise.',use='Never impute a word for an ungenerated tie branch. Compute optimistic per-prompt admissible standard color prefixes later. No changed acceptance rule.')
def locked35():
    m=panel28(M34);z=panel28(E34)['obs'].reshape(-1,16)
    ii=np.flatnonzero(z[:,13]==z[:,14]);o=sites31()['origin'][m['U'].ravel()[ii]]
    for k in np.unique(o[:,0]):files15(DIR30[k],['hs40.npy'])
    hs=[fetch30(o,40,3)];items=[[0,int(j)]for j in ii];a=[z[ii]]
    d=G35/'local'
    for h in range(1,len(book(G35)['sizes'])+1):
        with np.load(d/f'g{h}.npz')as f:
            S=f['scores'];pos=np.flatnonzero(S[:,13]==S[:,14])
            if not len(pos):continue
            hs.append(np.load(d/f'g{h}_hs40.npy',mmap_mode='r')[pos])
            a.append(S[pos]);items.extend([[h,int(j)]for j in f['ids'][pos]])
    return items,np.concatenate(hs),np.concatenate(a)
def proj35(q,d,H,obs):
    t,old,log=gpu_entry(d,600)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        scores=[];ties=[]
        for k in range(0,len(H),64):
            v=t.from_numpy(H[k:k+64]).view(t.bfloat16).cuda()
            y=net.logits(t.nn.functional.pad(v,(0,0,0,64-len(v))))[:len(v)].float()
            need(y.shape[1]==151936,'vocabulary')
            z,idx=y.topk(2,1)
            groups=t.stack([t.logsumexp(y[:,j],1)for j in net.hues],1)
            replay=t.cat([groups,idx,z],1).cpu().numpy();scores.append(replay)
            need(np.array_equal(replay,obs[k:k+len(v),:15]),'tie score replay')
            match=(y==z[:,:1]).nonzero().cpu().numpy()
            ties.extend([match[match[:,0]==i,1].tolist()for i in range(len(v))])
            log('maxima',min(k+64,len(H)),len(H))
    np.save(d/'replay.npy',np.concatenate(scores));save(d/'maxima.json',ties)
def examine35(d,obs):
    rt=read(d/'runtime.json');need(rt['runtime']==b.runtime_identity()and rt['offline']and rt['plan']==file_sha(Z35/'offline_plan.json'),'runtime')
    ties=read(d/'maxima.json')
    need(np.array_equal(np.load(d/'replay.npy'),obs[:,:15])and len(ties)==len(obs),'replay')
    need(all(set(v[11:13].astype(int))<=set(w) and w==sorted(set(w))and len(w)>=2 for v,w in zip(obs,ties)),'maximal')
    return dict(tied=len(obs),counts={str(k):v for k,v in sorted(Counter(map(len,ties)).items())},limit=TIES35)
def main35ties():
    act=sys.argv[1];need(act in ['local','verify'],'mode')
    print(parent.now(),'ties',act,flush=True)
    q=prior35();check35(G35);items,H,obs=locked35()
    need(0<len(H)<1500,'jobs')
    p=plan35(q,__file__,dict(details=TIES35,items=digest(items),shape=list(H.shape),hs=hashlib.sha256(H.tobytes()).hexdigest()),[G35,C35],['p4535_words.py','p4440_order.py','p4508_local.py','p4530_base.py'])
    d=Z35/'local'
    if act=='local':
        with GpuLease():
            d,ix=begin16(Z35,p,True)
            try:
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                save(d/'items.json',items);proj35(q,d,H,obs)
                save(d/'conclusion.json',examine35(d,obs));ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(Z35/'offline_plan.json')==p and read(d/'items.json')==items and book(Z35)==examine35(d,obs),'receipt')
    print(parent.now(),check35(Z35),book(Z35)['counts'],flush=True)
if __name__=='__main__':main35ties()
