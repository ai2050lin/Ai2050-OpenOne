"""Trace a fixed group across the three independent language factors and downstream."""
from p4779_stats import *
import p4779_stats as d
from itertools import combinations
def cos(x,y):return float((x*y).sum()/max(1e-16,np.linalg.norm(x)*np.linalg.norm(y)))
def atlas():
    d.load();check_write(R,1<<30);release.mkdir(exist_ok=True)
    F=read(prev/'main/lock.json');nat=[];responses=[];decomp=[];layers=[]
    def describe_node(node,x):
        x=np.asarray(x,dtype=float).reshape(n,-1)
        for pair,key in enumerate(['LR','XY']):
            # Complete 2^3 design per prompt family and cue. Vector energy, not parameter count.
            for h in [0,1]:
                i=a[(mode==h)&(lex==pair)&d.valid];z=x[i].reshape(-1,8,x.shape[1])
                centered=z-z.mean(1,keepdims=True);ss=float((centered**2).sum()/8);test=0
                for sz in [1,2,3]:
                    for factors in combinations(effects,sz):
                        signs=np.prod([effects[k][i]*2-1 for k in factors],axis=0)
                        c=(z*signs.reshape(-1,8,1)).mean(1)
                        energy=float((c*c).sum());test+=energy
                        nat.append(dict(node=node,key=key,mode=h,contrast='*'.join(factors),pairs=len(c),
                            share=energy/max(ss,1.e-20),rms=(energy/len(c))**.5,
                            meanCoefficient=c.mean() if x.shape[1]==1 else '',repeat=float(len(c)*np.linalg.norm(c.mean(0))**2/max(energy,1e-20))))
                assert np.isclose(test,ss,atol=1e-9,rtol=1.e-6)
    for l in range(14,21):
        item=F[str(l)]
        describe_node(f'B{l}/H{item["H"][0][0]}',join(f'{l}H'))
        for k in ['G','U','M']:
            x=join(f'{l}'+k)
            for col,uid in enumerate(item['M'][0]):describe_node(f'B{l}/U{uid}/{k}',x[:,col])
    describe_node('B17/H27',join('enter27',1)[0])
    for code,h in [('8','B15/H8'),('24','B17/H24'),('27','B17/H27')]:
        describe_node(h+'/projection',join('proj'+code))
    nodes=[('B18/U10857/'+k,x.T[:,:,None])for k,x in [('G',d.G),('U',d.U),('applied',d.ap)]]
    for k in ['edge21','edge28','gate31','up31','z31']:
        x=join(k,1)
        if k.startswith('edge'):nodes.append(('B21/H15' if k=='edge21' else 'B28/H0',x))
        else:nodes.extend((f'B31/U{uid}/{k}',x[:,:,t:t+1])for t,uid in enumerate(anchor))
    for node,x in nodes:
        if not node.startswith('B18/'):describe_node(node,x[0])
        for h in [0,1]:
            i=a[d.valid&(mode==h)]
            for c,arm in enumerate(arms):
                dx=x[c,i]-x[0,i]
                responses.append(dict(node=node,mode=h,arm=arm,n=len(i),mean=float(dx.mean())if dx.shape[1]==1 else '',
                    rms=float(np.mean(np.sum(dx*dx,-1))**.5),cosFlip=cos(dx,x[0,i^1]-x[0,i])if c else '',
                    m=d.m[i,c].mean(),ok=int(d.hit[i,c].sum())))
    for pair,key in enumerate(['LR','XY']):
        for h in [0,1]:
            i=a[d.valid&(mode==h)&(lex==pair)]
            for arm,y in d.split.items():
                v=d.du[i,j(arm)]
                for b,x in y.items():
                    decomp.append(dict(key=key,mode=h,arm=arm,source=b,mean=x[i].mean(),absMean=abs(x[i]).mean(),
                        projection=x[i]@v/(v@v),against=int((v*x[i]<0).sum()),n=len(i)))
            for w,z in d.seg.items():
                for sl in np.unique(slot[i]):
                    r=i[slot[i]==sl]
                    layers.append(dict(key=key,mode=h,slot=sl,window=w,**{k:x[r].mean()for k,x in z.items()}))
    for name,ar in [('natural.csv',nat),('response.csv',responses),('up.csv',decomp),('windows.csv',layers)]:table(name,ar)
    par=base/'p4778/llama.json'
    write(release/'llama.json',dict(run=run,parent=dict(path='../p4778/llama.json',sha=sha(par)),weights=read(R/'verified.json'),
        evidence={k:sha(R/k)for k in ['main3/done.json','main3_seal.json','aligned/done.json','aligned_seal.json','seal.json','protocol.md','case_results.jsonl','conclusion.json','audit.json']},
        layers={str(l):F[str(l)]for l in range(14,21)},position='last colon, first prediction',arms=spec,additionalHead=[17,27],anchor=anchor))
    print(len(nat),len(responses),len(decomp),len(layers))
if __name__=='__main__':atlas()
