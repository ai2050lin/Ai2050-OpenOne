"""Behaviour qualification and locked disjoint colour-matched blocks."""
from p4653_panel import *
import itertools
tags=['qwen','glm']
def root(tag):return B/(tag[0]+'1')
def blocknames(tag):
    rr=read(B/(tag+'.json'))[:-2]
    return [[set(o['ids'][o['start']:o['end']])for o in rr[i:i+6:2]]for i in range(0,len(rr),6)]
def select():
    check_write(B,100<<20)
    items=read(B/'items.json');n=len(items);ids=np.arange(n)
    gold=np.array([o['gold']for o in items]);name=[o['names'][0]for o in items]
    y=[];ok=[];info={}
    for tag in tags:
        p=root(tag)
        for k,h in read(p/'done.json').items():assert sha(p/k)==h
        s=np.load(p/'y.npy');a=blocknames(tag)
        good=s[:-2].reshape(n,3,2,11).argmax(-1)==gold[:,None,None]
        clean=np.array([not any(x&z for x,z in itertools.combinations(r,2))for r in a])
        info[tag]=dict(correct=good.sum(0).tolist(),complete=int(good.all((1,2)).sum()),neutral=s[-2:].argmax(1).tolist(),clean=int(clean.sum()))
        y.append(good);ok.append(clean)
    passed=np.stack(y).all(0);full=passed.all((1,2));first=passed[:,:,0].all(1)
    clean=np.stack(ok).all(0)
    print(info,'full',full.sum(), 'first',first.sum(),'clean', (full&clean).sum())
    blocks=[]
    def sig(i):return hashlib.sha256(name[i].encode()).hexdigest()
    for c in sorted(set(gold)):
        ordered=sorted(ids[(gold==c)&first&clean].tolist(),key=lambda i:(not full[i],sig(i)))
        print(colors[c],len(ordered),sum(full[ordered]),[name[i]for i in ordered])
        # Partition in order, avoid reusing a third guard between different blocks.
        while len(ordered)>=3:
            m=len(ordered);k=3 if m in (3,6,7) else (5 if m==5 else 4)
            if sum(full[ordered])==3:k=3
            b=ordered[:k];ordered=ordered[k:]
            blocks.append(b)
    dirs=[]
    for g,b in enumerate(blocks):
        for j in range(0,len(b)-1,2):
            for d in [0,1]:
                i=b[j+d];w=b[j+1-d];other=b[(j+2)%len(b)]
                dirs.append(dict(a=i,b=w,c=other,block=g,gold=int(gold[i]),new=1 if gold[i]!=1 else 8,pair=int(len(dirs)//2),strict=bool(full[i] and full[w] and full[other]),strictAB=bool(full[i]and full[w])))
    print('directions',len(dirs),'strict',sum(o['strict']for o in dirs),'strictAB',sum(o['strictAB']for o in dirs),'blocks',len(blocks))
    # Reserve complete intervention blocks together. The remaining objects calibrate gradient prediction.
    lock={i for b in blocks for i in b}
    for i,o in enumerate(items):
        o.update(index=i,full=bool(full[i]),first=bool(first[i]),clean=bool(clean[i]),heldout=i in lock,passes=[v[i].tolist()for v in y])
    write(B/'qualification.json',dict(items=items,models=info,blocks=blocks,dirs=dirs))
if __name__=='__main__':select()
