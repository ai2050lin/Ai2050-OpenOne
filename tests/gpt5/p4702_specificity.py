"""Post-hoc: selected vs distractor mismatch, additive null, independent role checks."""
from p4702_score import *
def detail(tag):
    a=dict(np.load(R/tag[0]/'arms.npz'))
    i=a['rec'];u=a['base'].astype(float)
    x=center(u[i]);t=center(u[i^2]);y=center(u[i^1])
    v={k:center(a[k].astype(float))for k in a if k not in ('rec','cal','base','donor')}
    picked=np.isin(i//2%4,[0,3])
    cal=winner(a['cal']);fo=cal[i//64*3];ref=cal[i//64*3+2]
    aligned=(fo!=ref)&(winner(x)==np.where(picked,fo,ref))&(winner(t)==np.where(picked,ref,fo))
    result={}
    for key,dest in [('keep',x),('turn',t),('other',y)]:
        k=v['otherName']if key=='other'else v['name']
        s=v['otherSix']if key=='other'else v[key+'6']
        z=v[key+'Pair'];w=v.get(key+'Wrong')
        sel=picked if key=='keep'else ~picked if key=='turn'else picked
        r={}
        for typ,m in [('all',i>0),('target',sel),('distractor',~sel)]:
            en=sq(s-dest);ep=sq(z-dest);ea=sq(k+s-x-dest)
            b=dict(n=int(m.sum()),pairVsSix=ratio((en-ep)[m],en[m]),pairVsAdditive=ratio((ea-ep)[m],ea[m]),
                hitSix=int((winner(s[m])==winner(dest[m])).sum()),hitPair=int((winner(z[m])==winner(dest[m])).sum()))
            if w is not None:
                b.update(mismatch=ratio((sq(w-dest)-ep)[m],en[m]),wrongHits=int((winner(w[m])==winner(dest[m])).sum()))
            r[typ]=b
        if key=='turn':
            r['aligned']={'n':int(aligned.sum()),'groups':len(np.unique(i[aligned]//64)),
                **{arm:int((winner(buf[aligned])==winner(dest[aligned])).sum())for arm,buf in zip(('name','six','pair','wrong'),(k,s,z,w))}}
        result[key]=r
    print(tag,'turn aligned',result['turn']['aligned'])
    for key in ('keep','turn'):
        print(key,'mismatch target, other, vs additive',np.round([result[key][typ]['mismatch']for typ in ('target','distractor')]+[result[key]['all']['pairVsAdditive']],3))
    write(R/f'{tag}_detail.json',result)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:detail(tag)
