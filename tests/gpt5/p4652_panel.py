from p4651_panel import *
import numpy as np
from collections import Counter
B=P/'p4652'
def panel():
    tags=['qwen','glm']
    old={k:read(L/(k+'.json'))[:64] for k in tags}
    tok={k:Tokenizer.from_file(str((Q if k=='qwen'else G)/'tokenizer.json'))for k in tags}
    pool=read(P/'p4645/panel.json')['rows']
    def enc(t,n):return tok[t].encode(n,add_special_tokens=False).ids
    def init(n):
        return {k:enc(k,n)for k in tags}
    def text(o):return o['rows'][0]['text'].split('\n')[-2]
    exclude={text(o)for o in old['qwen']}
    names={v['names'][0]:(v,init(v['names'][0]))for v in pool if v['names'][0] not in exclude}
    out={k:[] for k in tags}
    for i,o in enumerate(old['qwen']):
        name=text(o);a=init(name);g=init(name.split()[0])
        def overlap(t,y):
            v=set(y)
            return bool(v&set(g[t])),bool(v&(set(a[t])-set(g[t])))
        cand=[n for n,(v,h)in names.items()if v['family']!=o['cluster'] and v['gold']==o['gold'] and max(map(len,h.values()))<=10]
        def cls(n):return [overlap(k,names[n][1][k])for k in tags]
        s=[n for n in cand if all(not l and r for l,r in cls(n))]
        f=[n for n in cand if all(l and not r for l,r in cls(n))]
        z=[n for n in cand if not any(x or y for x,y in cls(n))]
        def dist(n):return sum(abs(len(a[t])-len(names[n][1][t])) for t in tags)
        def pre(n):return n.split()[0]
        def shared(n):return sum(len(set(a[t])&set(names[n][1][t]))for t in tags)
        if not s:s=[n for n in cand if all(x or y for x,y in cls(n))]
        if not f:f=s
        assert s and z and f
        zg={pre(n)for n in z}
        x=min(s,key=lambda n:(pre(n)not in zg,dist(n),-shared(n),n))
        y=min(z,key=lambda n:(pre(n)!=pre(x),sum(abs(len(names[x][1][t])-len(names[n][1][t]))for t in tags),dist(n),n))
        h=min(f,key=lambda n:(n==x,-sum(names[n][1][t][0]==g[t][0]for t in tags),dist(n),-shared(n),n))
        for k in tags:
            r=old[k][i]
            tr=r['rows'][0]
            before,after=tr['text'].split('\n'+name+'\n')
            assert tr['ids'][tr['start']:tr['end']]==a[k]
            def add(n,post=after):
                tx=before+'\n'+n+'\n'+post;v=tok[k].encode(tx).ids
                s=tr['start'];e=s+len(enc(k,n))
                assert v[s:e]==enc(k,n)
                return dict(text=tx,ids=v,start=s,end=e)
            ext=[add(n)for n in (x,y,h)]+[add(name,'Petal colour is usually')]
            r.update(name=name,external=[dict(name=n,family=names[n][0]['family'],id=names[n][0]['id'],match=overlap(k,names[n][1][k]))for n in (x,y,h)],matched=pre(x)==pre(y))
            r['rows']+=ext;out[k].append(r)
    for k,v in out.items():
        print(k,max(len(y['ids'])for r in v for y in r['rows']),sum(r['matched'] for r in v),[Counter(tuple(o['external'][j]['match'])for o in v) for j in range(3)])
        write(B/(k+'.json'),v)
if __name__=='__main__':
    check_write(B,3<<30)
    assert not (B/'seal.json').exists()
    assert sha(L/'final.json')=='09dac31542de9c13a8b388827c6ace534d59cadad0a876125b3664cdbd1640cf'
    assert sha(P/'p4645/panel.json')=='64a007cf52acea8c90fd5a525072fe904b1fa190e5ac4658b91d1285601ecf71'
    panel()
    files=read(L/'seal.json')
    files.update(read(L/'final.json')['files'])
    for k,h in files.items():
        if 'model-' in k:print(time.strftime('%T'),k,flush=True)
        assert sha(ROOT/k)==h,k
    for v in [B/'qwen.json',B/'glm.json',L/'final.json',P/'p4645/panel.json',B/'protocol.md',Path(__file__)]:
        files[str(v.relative_to(ROOT))]=sha(v)
    write(B/'seal.json',files)
    print('ok',time.strftime('%T'))
