"""Secondary analyses: lengths, identity crossover, and the season margin under matched K."""
from p4750_score import *
def secondary(k):
    d=R/k;doc=read(R/(k+'.json'));r=read(R/(k+'_scores.json'))
    n=len(doc['test']);m=len(doc['color'])
    data=np.load(d/'test.npz')
    y=data['logits'].reshape(2,12,n+2*m,15).astype(float)
    summary={}
    for part,lo,shift in [('test',0,0),('color',n,0),('season',n+m,11)]:
        seq=doc[part];count=len(seq)
        a=y[:,:,lo:lo+count,shift:15 if shift else 11]
        idx=np.arange(count)
        gold=np.array([v['gold']-shift for v in seq])
        clean,eq,l=eligible(seq)
        er=energy(a-a[:,:1])
        # Hold K fixed between alias donors while exchanging V, then reverse the roles.
        if shift:
            effect=a[:,:,idx,gold]-a[:,:,idx,gold[idx^2]]
        else:
            effect=-er
        sel=.5*(effect[:,5]+effect[:,7]-effect[:,8]-effect[:,6])
        content=.5*(effect[:,5]+effect[:,8]-effect[:,7]-effect[:,6])
        joint=effect[:,5]+effect[:,6]-effect[:,8]-effect[:,7]
        keys=dict(all=idx,equal=idx[eq],cleanEqual=idx[clean&l],strict=np.array(r[part]['strictRows'],int))
        summary[part]={}
        for label,pick in keys.items():
            if not len(pick):continue
            v=effect[:,:,pick]
            result=dict(n=len(pick),sourceContrast=v.mean((0,2)).tolist(),
                selection=float(sel[:,pick].mean()),content=float(content[:,pick].mean()),interaction=float(joint[:,pick].mean()),
                sameLabelRestore=float((er[:,6,pick]-er[:,5,pick]).mean()))
            if label=='all':
                result['gapCI']=ci((effect[:,5]-effect[:,6]).mean(0))
            summary[part][label]=result
    write(R/(k+'_extra.json'),summary)
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:secondary(k)
