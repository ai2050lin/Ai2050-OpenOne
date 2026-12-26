from p4660_base import *

def locations(tag,test):
    if test:
        return B,folder(tag,2),read(B/(tag+'.json'))
    return O58,O58/(tag[0]+'1'),read(O58/(tag+'.json'))[376:]

def matched(items,rows):
    n=len(items)
    refs=np.full((2,n,3),-1,int)
    for j in range(2):
        words=[]
        for model in rows:
            rr=model[j*len(model)//2:][::2]
            words.append([rr[a['index']]['ids'][rr[a['index']]['start']:rr[a['index']]['end']] for a in items])
        uses=np.zeros(n,int)
        for i,a in enumerate(items):
            refs[j,i,0]=i^1
            for r in (1,2):
                candidates=[]
                for k,b in enumerate(items):
                    if k//2==i//2 or (a['gold']==b['gold'])!=(r==1):continue
                    if any(len(w[i])!=len(w[k]) for w in words):continue
                    shared=sum(len(set(w[i])&set(w[k])) for w in words)
                    candidates.append((a['group']==b['group'],not b['both'],shared,uses[k],(k-17*i)%n,k))
                if candidates:
                    k=min(candidates)[-1]
                    refs[j,i,r]=k
                    uses[k]+=1
    return refs

def make_design(test):
    prefix='test' if test else 'train'
    items=read((B if test else O58)/'pairs.json')
    rows=[locations(tag,test)[2]for tag in tags]
    refs=matched(items,rows)
    np.save(B/(prefix+'_refs.npy'),refs)
    for j,x in enumerate(refs):
        print(prefix,j,'targets',len(x),'ref coverage',(x>=0).sum(0),'complete strict',sum(a['both']and min(r)>=0 for a,r in zip(items,x)))
    return B/(prefix+'_refs.npy')

def prepare():
    check_write(B,12<<30)
    assert not (B/'seal.json').exists()
    seal=read(B/'upstream.json')
    files=[Path(__file__),B/'protocol.md',B/'upstream.json',make_design(False),code/'p4660_kv.py']
    for tag in tags:
        src=check(O59/(tag[0]+'1'))
        D=np.load(src/'d.npy').reshape(-1,2*(5120 if tag=='qwen' else 4096)).astype(float)
        gram=D@D.T
        eig,vec=np.linalg.eigh(gram)
        base=(vec[:,-6:].T@D)/np.sqrt(eig[-6:,None])
        assert np.max(abs(base@base.T-np.eye(6)))<1e-6
        scale=float(np.median(np.linalg.norm(D,axis=-1)))
        out=B/(tag+'_probes.npy')
        np.save(out,base[::-1]*scale)
        files.extend([out,src/'d.npy',src/'out.npz'])
    for f in files:seal[str(f.relative_to(ROOT))]=sha(f)
    write(B/'seal.json',seal)
if __name__=='__main__':prepare()
