"""Enumerate all observed eligible foils. Compare full conditional functions at the same question."""
from p4688_metrics import *
def panel_joint():
    rows=read(B/'qwen_test.json')
    glm=read(B/'glm_test.json')
    m=len(rows)
    inds=np.arange(m)
    a=inds[inds%12<6]
    src=np.array([r['source']for r in rows])
    dst=src[inds^1]
    assert all((r['text'],r['source'])==(u['text'],u['source'])for r,u in zip(rows,glm,strict=True))
    known={}
    for tag in models:
        x=np.load(B/tag[0]/'arms.npz')['base']
        yes=winner(x)==src
        known[tag]=yes&yes[inds^1]
    both=known['qwen']&known['glm']
    lengths=[(len(r['ids']),len(u['ids']))for r,u in zip(rows,glm)]
    def tokens(r):return set(r['ids'][r['lo']:r['hi']])
    family=[tokens(r)for r in rows]
    other=[tokens(r)for r in glm]
    def disjoint(i,j):return family[i].isdisjoint(family[j]) and other[i].isdisjoint(other[j])
    frames={}
    for i in a[::2]:
        if rows[i]['kind']=='D':continue
        pool=[j for j in range(i%6,m,6)if j//12!=i//12 and (src[j],dst[j])==(src[i],dst[i]) and
              (j%12<6 or rows[j]['kind']!='D')]
        stable=both[i]and both[i+6]
        diff=src[i]!=dst[i]
        lexical=rows[i]['kind']=='A'
        for key,req,length,dis in [('all',False,True,False),('strict',True,True,False),
                                    ('relaxed',True,False,False),('disjoint',True,True,True)]:
            if req and not stable:continue
            foils=[j for j in pool if (not req or both[j])and(not length or lengths[j]==lengths[i+6])and
                   (not dis or disjoint(i,i+6) and disjoint(i,j))]
            if not foils:continue
            ident=key+('_A'if lexical else '_S')+('_diff' if diff else '_same')
            frames.setdefault(ident,[]).append([int(i),list(map(int,foils))])
    write(B/'pairs.json',frames)
    with (B/'qualified.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(['index','name','alternate','type','frame','outside','inside','naturalKnown','alternateKnown','allMatchedFoils','disjointFoils'])
        for i in a[::2]:
            def ok(key):return '|'.join(rows[j]['name']for k in frames for a,v in frames[k] if a==i and k.startswith(key+'_')for j in v)
            w.writerow([i,rows[i]['name'],rows[i+6]['name'],rows[i]['kind'],rows[i]['frame'],colors[src[i]],colors[dst[i]],both[i],both[i+6],ok('strict'),ok('disjoint')])
    print('eligible A distinct pairs',len(set(i//12 for i in a if both[i]and both[i+6]and src[i]!=dst[i]and rows[i]['kind']=='A')))
    return rows,frames
def compute(rows,groups,tag):
    d=B/tag[0]
    z=dict(np.load(d/'arms.npz'))
    y=truth(d)
    g=center(z['on']-z['self'])
    vals=np.load(d/'values.npy',mmap_mode='r')
    # Standardize V relative to all names in each prompt; geometric check is descriptive.
    v=vals.copy().reshape(40,-1,6,vals.shape[-1])
    v-=v.mean(1,keepdims=True)
    v=v.reshape(vals.shape)
    v/=np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
    def dist(i,j):
        ids=[c for c in range(11)if c not in (rows[i]['source'],rows[i]['goal'])]
        def direct(x):
            u=x[i:i+2][:,ids]-x[j:j+2][:,ids]
            return float(np.std(u,axis=1).mean())
        # compare position-matched role pairs and all layers
        return np.r_[direct(g),direct(y[:,0]),direct(y[:,1]),direct(y[:,2]),
                     (1-(v[:,i:i+2]*v[:,j:j+2]).sum(-1)).mean(1)]
    result={}
    with (B/f'{tag}_triples.csv').open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.writer(f);writer.writerow(['group','i','alias','matched','otherCount','actualDistance','foilDistance','advantage'])
        for key,group in groups.items():
            obs={}
            for i,candidates in group:
                ref=dist(i,i+6)
                # Average spellings of the same wrong object before averaging distinct wrong objects.
                controls={}
                for j in candidates:controls.setdefault(j//12,[]).append(dist(i,j))
                foil=np.mean([np.mean(vs,0)for vs in controls.values()],0)
                obs.setdefault(i//12,[]).append(np.r_[ref[0],foil[0],foil-ref])
                writer.writerow([key,i,i+6,'|'.join(map(str,candidates)),len(controls),ref[0],foil[0],foil[0]-ref[0]])
            stats=stat(np.array([np.mean(a,0)for a in obs.values()]))
            result[key]=dict(n=len(obs),frames=len(group),names=[rows[j*12]['obj']for j in obs],
                contrasts=sum(len({j//12 for j in c})for _,c in group),
                alias=stats[0],wrong=stats[1],gain=stats[2],write=stats[3],slope=stats[4],initial=stats[5],geometry=stats[6:])
            if key.endswith('A_diff'):print(tag,key,len(obs),len(group),stats[2:5])
    write(B/f'{tag}_aliases.json',result)
if __name__=='__main__':
    rows,frames=panel_joint()
    for tag in models:compute(rows,frames,tag)
