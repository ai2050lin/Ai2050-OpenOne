"""Catalogue-matched behavioural control. Average controls within item/frame first."""
from p4689_review import *
def alias():
    panel=[read(B/f'{tag}_test.json')for tag in models]
    z=[np.load(B/tag[0]/'arms.npz')['base'].astype(float)for tag in models]
    info={}
    for j,r in enumerate(panel[0]):
        if r['dev'] or r['category']!='plant':continue
        assert panel[1][j]['text']==r['text']
        info.setdefault((r['obj'],r['frame']),{})[r['version'],r['role']]=j
    def ids(i,p):
        r=p[i]
        return r['ids'][r['lo']:r['hi']]
    def ok(a,y):
        return all(y[a+r].argmax()==panel[0][a]['gold'][r] for r in [0,1])
    tab=[]
    for (obj,f),m in info.items():
        i,j=m[0,0],m[1,0]
        assert i+1==m[0,1]and j+1==m[1,1]
        r=panel[0][i]
        tab.append(dict(obj=obj,f=f,i=i,j=j,family=r['family'],names=r['names'],
            pair='/'.join(colors[k]for k in r['gold']),both=all(ok(a,y)for a in (i,j)for y in z),
            alias=all(ok(j,y)for y in z),latin=all(ok(i,y)for y in z),
            clean=all(not set(ids(i,p))&set(ids(j,p))for p in panel)))
    def match(a,b):return a['obj']!=b['obj']and a['pair']==b['pair']and a['f']==b['f']and b['alias']
    def same(a,b):return all(len(ids(a['j'],p))==len(ids(b['j'],p))for p in panel)
    def nolex(a,b):return a['clean']and all(not set(ids(a['i'],p))&set(ids(b['j'],p))for p in panel)
    pairs=[]
    for a in tab:
        if not a['both']:continue
        for b in tab:
            if not match(a,b)or not same(a,b):continue
            i,j,k=a['i'],a['j'],b['j']
            row=dict(obj=a['obj'],family=a['family'],foil=b['obj'],foilFamily=b['family'],f=a['f'],
                     clean=nolex(a,b),pair=a['pair'],bothWrong=b['both'],i=i,j=j,k=k)
            keep=np.delete(np.arange(11),panel[0][i]['gold'])
            for t,y in zip(models,z):
                def contrast(u):return center((y[u]-y[u+1])[keep])
                actual=np.linalg.norm(contrast(i)-contrast(j))
                foil=np.linalg.norm(contrast(i)-contrast(k))
                row[t]=[actual,foil,foil-actual]
            pairs.append(row)
    def count(a):
        return dict(objects=len(set(x['obj']for x in a)),families=len(set(x['family']for x in a)),
            frames=len(set((x['obj'],x['f']) for x in a)),rows=len(a),
            colors={p:len(set(x['obj']for x in a if x['pair']==p))for p in sorted(set(x['pair']for x in a))})
    def summary(a):
        r=count(a)
        if a:
            keys=sorted(set((x['obj'],x['family'])for x in a))
            for t in models:
                means=np.array([np.mean([np.mean([x[t]for x in a if x['obj']==obj and x['f']==f],0)
                        for f in sorted(set(x['f']for x in a if x['obj']==obj))],0)for obj,_ in keys])
                r[t]=dict(true=means[:,0].mean(),foil=means[:,1].mean(),diff=ci(means[:,2],[k[1]for k in keys]),
                          wins=int((means[:,2]>0).sum()))
        return r
    results={key:count([x for x in tab if x.get(key,True)])for key in ['total','latin','alias','both']}
    results.update(strict=summary(pairs),clean=summary([x for x in pairs if x['clean']]),
        bothWrong=summary([x for x in pairs if x['bothWrong']]),
        differentFamily=summary([x for x in pairs if x['family']!=x['foilFamily']]))
    results['byColor']={k:summary([x for x in pairs if x['pair']==k])for k in results['strict']['colors']}
    write(B/'qualified.json',tab)
    write(B/'pairs.json',pairs)
    write(B/'identity.json',results)
    print(results['strict'],results['clean'])
if __name__=='__main__':alias()
