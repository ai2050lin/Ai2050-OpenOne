from p4796_brief import *
from p4793_stats import save,paired
import collections,csv
def verified(stage):
    for k,v in read(R/stage/'done.json').items():assert sha(R/stage/k)==v
    return read(R/stage/'outputs.json')
# Fixed cross name + same color foil with different second fact
def pair(folder=R):
    p=read(folder/'panel.json');b=read(folder/'base/outputs.json')
    index={(x['entity'],x['alias'],x['form'],x['slot']):x for x in b}
    roots=list(dict.fromkeys(x['entity'] for x in b))
    names={(x['entity'],x['alias']) for x in b}
    def tag(r,a,j):return [index[r,a,j,s]for s in ('skin','flesh')]
    def col(t):return tuple(x['colors'][0]if x['at']>=0 and x['colors'][0]in groups else None for x in t)
    def ids(x):return set(p['seq'][x['seq']][i]for i in p['spans'][x['seq']])
    def clean(t):
        return all(not x['echo'] and x['kind']=='fruit' and x['entity'] not in ('yuzu','papaya','cantaloupe','mandarin orange') for x in t)
    def ok(t):return col(t)==tuple(x['label']for x in t)
    pairs=[]
    for r,a in sorted(names):
        if not a:continue
        for w in roots:
            if r==w or (w,a)not in names:continue
            for reverse in [False,True]:
                u,v=(a,0) if reverse else (0,a)
                for axis in (0,1):
                    matches=collections.defaultdict(list)
                    for j in range(3):
                        x=tag(r,u,j);y=tag(r,v,j);z=tag(w,v,j)
                        c=col(x);d=col(z)
                        if None in c+d or c!=col(y)or c[axis]!=d[axis]or c[1-axis]==d[1-axis]:continue
                        lx,ly,lz=[len(p['spans'][t[0]['seq']]) for t in (x,y,z)]
                        apart=not (ids(x[0]) & (ids(y[0])|ids(z[0])))
                        strict=apart and all(clean(t) and ok(t)for t in (x,y,z)) and not (a==2 and (r in ('lychee','passion fruit','watermelon','kiwi','papaya') or w in ('lychee','passion fruit','watermelon','kiwi','papaya')))
                        matches[c,d].append(dict(form=j,x=[q['seq']for q in x],y=[q['seq']for q in y],z=[q['seq']for q in z],equal=ly==lz,span=[lx,ly,lz],distance=abs(ly-lz),apart=apart,strict=strict))
                    for (c,d),m in matches.items():
                        tight=[i for i in m if i['strict']]
                        if len(tight)>=2:m=tight
                        pairs.append(dict(root=r,wrong=w,alias=a,reverse=reverse,common=axis,colors=c,foil=d,forms=m,n=len(m),strict=len(tight),equal=sum(i['equal']for i in m),dist=sum(i['distance']for i in m),apart=sum(i['apart']for i in m)))
    return b,p,pairs
if __name__=='__main__':
    b,p,pairs=pair()
    for a in [1,2,3]:
        for rev in [False,True]:
            sub=[q for q in pairs if q['alias']==a and q['reverse']==rev]
            print(a,rev,len(sub),[(axis,len(set(z['root']for z in sub if z['common']==axis and z['n']>=n)),len(set(z['root']for z in sub if z['common']==axis and z['strict']>=n)))for axis in (0,1)for n in (1,2)])
