"""P4551. Test if B0's previously extracted value row space explains independent name matching."""
from p4551_base import *
from p4550_identity import evaluate
HASH='98dcd20540877f2a43c8cd6d5dd2ef31b8557337b4fd981d936e73bec6349fbf'
def run(d,store):
    start=time.monotonic()
    q=cases();_,docs,pool=meta()
    idx,dev=(np.unique([e['subj']for e in q[p]['items']])for p in ['eval','dev'])
    saved=np.load(SRC50/'identity/local/items.npz')
    require(np.array_equal(saved['ids'],idx)and not set(idx)&set(dev),'same roster')
    f=BASE/'p4548/basis/local/basis.npz'
    require(sha(f)==HASH,'B0 basis')
    b=np.load(f);B=b['B'].astype(float);S=b['S']
    require(np.max(abs(B.T@B-np.eye(1024)))<1e-6,'right basis')
    f0=ROOT31/'span0.npy';require(sha(f0)==read(ROOT31/'index.json')['files'][f0.name],'input')
    cut=np.cumsum([0]+[z['pos'][0]-z['start']+1 for z in docs])
    mem=np.memmap(f0,mode='r',shape=(cut[-1],5120),offset=128,dtype='<u2')
    ids=np.r_[idx,dev];u=pool['U'][ids]
    eps=read(MODEL/'config.json')['rms_norm_eps']
    all0=[];all1=[]
    for j,k in u.reshape(-1,2):
        a=unpack(mem[cut[j]:cut[j+1]])
        require(np.array_equal(a,unpack(mem[cut[k]:cut[k+1]])),'h0')
        all0.append(a.mean(0));all1.append((a/np.sqrt(np.mean(a*a,1,keepdims=True)+eps)).mean(0))
    E=np.stack(all1);A=E@B;n=len(idx)
    g=pool['gen'][idx];fm=pool['family'][idx];gold=pool['gold'][idx]
    same=g[:,None]==g;clean=saved['plain']
    rng=np.random.default_rng(4551);rand=np.linalg.qr(rng.normal(size=(5120,484)))[0]
    methods={'raw':np.stack(all0),'rms':E,'top484':A[:,:484],'rand484':E@rand,'row1024':A,'null4096':E-A@B.T,'write484':A[:,:484]*S[:484],'write1024':A*S}
    report=[];allout={}
    for name,x in methods.items():
        xx=unit(x).reshape(len(ids),2,-1)
        v=unit(xx[:n]-xx[n:].mean(0))
        sim=v[:,1]@v[:,0].T
        for key,mask,ok in [('all',same,np.ones(n,bool)),('same',same&(gold[:,None]==gold),None),('plain',same,clean)]:
            if ok is None:ok=mask.sum(1)>=2
            z=np.stack([evaluate(a[:,:,None],mask)for a in (sim,sim.T)],1)
            k=key+'_'+name;allout[k]=z
            if name=='raw'and key!='plain':require(np.array_equal(z,saved[key+'_full_0']),'h0 replay')
            raw=allout[key+'_raw']
            both=z[:,:,1].all(1);full=raw[:,:,1].all(1)
            hit0,hit1=z[:,:,0].T
            rank=np.stack([hit0,hit1],1).mean(1)
            vals=dict(scientific=hit0,alias=hit1,both=both,vsRaw=rank-raw[:,:,0].mean(1),baseline=1/z[:,0,3],
                vsRms=rank-allout.get(key+'_rms',raw)[:,:,0].mean(1),vsTop=rank-allout.get(key+'_top484',raw)[:,:,0].mean(1))
            entry=summary49(dict(group=key,model=name,n=int(ok.sum()),count=int(both[ok].sum()),common=int((both&full&ok).sum())),group(fm[ok],g[ok]),{id0:val[ok]for id0,val in vals.items()})
            if name=='raw':
                for col in ['vsRms','vsRmsLo','vsRmsHi','vsTop','vsTopLo','vsTopHi']:entry[col]=''
            if name=='rms':
                for col in ['vsTop','vsTopLo','vsTopHi']:entry[col]=''
            report.append(entry)
    print('subjects',len(idx),'time',time.monotonic()-start)
    check41(d,'input.csv',report,store)
    pack(d,'retrieval.npz',dict(**allout,ids=idx),store)
if __name__=='__main__':
    spec=dict(SPEC,basis=HASH,offlineStudy='Existing 475 species, one name at a time. Tokenwise RMS-normalized input then whole-name mean, project before norm and dev-register centering onto P4548 right basis top 484 or 1024, multiply by singular values for fixed-map write, compare random orthonormal 484 seed 4551, complement and raw. Bidirectional unique rank one and equal genus macro rates, null space only of fixed map. Retain fixed B0 advantage only above raw, normalized and random and in no-trigram group, not causal evidence. No label use outside same-color diagnostic.')
    calc(protocol('input',spec,['input'],['roster']),run)
