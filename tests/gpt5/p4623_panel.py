from p4623_base import *
from collections import defaultdict,Counter
def main():
    check_write(V,12<<30);assert not (V/'lock.json').exists()
    a=read(V/'pool.json');y=np.load(checked23('screen1')/'scores.npy')
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    enc=lambda r:tok.encode(r).ids
    mp=defaultdict(list)
    for i,r in enumerate(a):
        if np.all(y[i,:,:11].argmax(1)==r['gold']):mp[r['family'],r['gold']].append(i)
    def build(u):
        names=[a[i]['names'][j]for j in (0,1)for i in u]
        rows=[]
        for frame in range(2):
            for j,n in enumerate(names):
                attr='common'if j<2 else 'scientific'
                text=['Plant name: '+n+'\nIts '+attr+' name is:', 'Index entry\n'+n+'\nMatching '+attr+' name:'][frame]
                x,w=[enc(text+' '+names[k])for k in (j^2,j^3)]
                k=next((k for k,(p,b)in enumerate(zip(x,w))if p!=b),None)
                if k is None or x[:len(enc(text))]!=enc(text) or k>32:return None
                rows.append(dict(text=text,ids=x[:k],positive=x[k],negative=w[k],source=n,answer=names[j^2]))
        for tail in ['Flower color','Typical color of the flowers','What color are the blossoms','Color of its leaves','Usual leaf arrangement']:
            for n in names:
                text=prefix+n+'\n'+tail+(':' if 'arrangement'in tail else ': "')
                rows.append(dict(text=text,ids=enc(text),name=n))
        i,j=u
        return dict(family=a[i]['family'],same=a[i]['genus']==a[j]['genus'],gold=a[i]['gold'],target=8 if a[i]['gold']==1 else 1,ids=u,names=names,rows=rows)
    pairs=defaultdict(list)
    for (family,c),ix in sorted(mp.items()):
        ix=sorted(ix,key=lambda i:key(a[i]['id']))
        while len(ix)>1:
            i=ix.pop(0)
            for j in sorted(ix,key=lambda j:a[i]['genus']!=a[j]['genus']):
                b=build([i,j])
                if b:
                    pairs[family].append(b);ix.remove(j);break
    panel=sorted([p for l in pairs.values()for p in l],key=lambda p:key(p['ids']))
    rank=Counter()
    for p in panel:
        p['rank']=rank[p['family']];rank[p['family']]+=1
    v=sorted(panel,key=lambda p:p['rank'])[:48]
    for i,p in enumerate(v):
        k=min([j for j,u in enumerate(v)if u['family']!=p['family']],key=lambda j:(v[j]['gold']!=p['gold'],key((i,j))))
        p['ext']=k;p['rows']+=v[k]['rows'][12:16]
        assert len(p['rows'])==32
    assert not {x['family'] for x in v}&{x['family'] for x in read(old)['pairs']}
    print('eligible',sum(map(len,mp.values())),'pairs',len(panel),len(v),'families',len(set(u['family']for u in v)),'congeneric',sum(u['same']for u in v),'external match',sum(u['gold']==v[u['ext']]['gold'] for u in v),Counter(u['gold']for u in v),'width',max(len(r['ids'])for u in v for r in u['rows']))
    write(V/'pairs.json',v)
    write(V/'lock.json',{k:sha(V/k)for k in ['pairs.json','freeze.md','screen1/done.json','seal.json']})
if __name__=='__main__':main()
