from p4593_base import *
D93=D
D=P/'p4595'
PRE93='e279e8636f0eed06f1ed6b98709f5664df6ca240a514294dd47583cb136611c9'
def guard95():
    guard93();check(D93/'final.json',PRE93)
    check_write(D,14*2**30)
    for k,v in jsonread(D93/'final.json')['files'].items():
        if k.endswith(('p4593_gpu.py','p4593_base.py','panel.json')):check(ROOT/k,v)
def key95(x):return hashlib.sha256(('P4595'+str(x)).encode()).hexdigest()
def mk95():
    guard95()
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    pool=[x for x in jsonread(P89/'pool.json')['rows'] if x['clean'] and all(2<=len(i)<=11 for i in x['token'])]
    fs=sorted(set(x['family']for x in pool),key=key95)
    out={};seen=set()
    old=[{x['id'] for x in plants},{x['id']for x in jsonread(D92/'panel.json')['rows']},{x['id']for x in jsonread(D93/'panel.json')['rows']}]
    for h,split in enumerate(['dev','test']):
        candidates=[];group=defaultdict(list);alias=[];randoms=[]
        for x in pool:
            if x['family']not in fs[h::2]:continue
            for j in range(2):group[x['family'],len(x['token'][j]),j].append(x)
        for (f,n,j),vv in group.items():
            vv.sort(key=lambda x:key95(x['id']+str(j)))
            for a in vv:
                if j or len(a['token'][1])!=n:continue
                ww=[w for w in group.get((f,n,1),[]) if a!=w and a['gold']==w['gold']and a['genus']==w['genus']]
                if ww:
                    w=min(ww,key=lambda w:(abs(a['hits']-w['hits']),key95(w['id'])))
                    alias.extend([(a,0,a,1,'true'),(a,0,w,1,'wrong')])
            for i in range(1,len(vv),2):randoms.append((vv[i-1],j,vv[i],j,'random'))
            z=sorted(vv,key=lambda x:-x['hits'])
            while len(z)>1:
                a=z.pop(0)
                w=max(z,key=lambda x:(a['gold']!=x['gold'],x['hits']))
                z.remove(w)
                if a['gold']!=w['gold']:
                    if key95(a['id'])<key95(w['id']):a,w=w,a
                    candidates.append((a,j,w,j,'color'))
        def subsample(li,cap):
            buckets=defaultdict(list)
            for p in li:buckets[p[0]['family']].append(p)
            for v in buckets.values():v.sort(key=lambda p:(-min(p[0]['hits'],p[2]['hits']),key95(p[0]['id']+str(p[1]))) if p[-1]=='color' else (0,key95(p[0]['id']+str(p[1]))))
            return [v[i] for i in range(max(map(len,buckets.values()))) for v in buckets.values() if len(v)>i][:cap]
        main=subsample(candidates,330)
        def pair(p):return (p[1],*sorted([p[0]['id'],p[2]['id']]))
        used=set(map(pair,main))
        rand=subsample([p for p in randoms if pair(p)not in used],90)
        pairs=main+rand+alias
        rows=[];ix0={};cases=[]
        frames=['Typical blossom color','Usual flower hue' if h==0 else 'Typical bloom hue']
        def add(a,j):
            k=a['id'],j,fr
            if k not in ix0:
                ids0=a['token'][j]
                text='Plant catalog.\nSpecies\n'+a['names'][j]+'\n'+frames[fr]+': "'
                ids=tk.encode(text).ids
                need(ids[5:-7]==ids0,'tokens '+text)
                ix0[k]=len(rows)
                rows.append(dict(id=a['id'],genus=a['genus'],family=a['family'],gold=a['gold'],form=j,frame=fr,ids=ids,text=text,start=5,end=len(ids)-7))
            return ix0[k]
        for fr in range(2):
            for a,j,w,k,kind in pairs:cases.append(dict(a=add(a,j),b=add(w,k),kind=kind))
        ids={z['id']for z in rows};need(not seen.intersection(ids),'split');seen.update(ids)
        print(split,len(rows),len(ids),Counter(q['kind'] for q in cases[::1][:len(pairs)]),len({p[0]['family']for p in main}),len({p[0]['family']for p in alias}))
        out[split]=dict(rows=rows,cases=cases,overlap=[len(ids&s)for s in old])
    out.update(protocol=sha(D/'protocol.md'),pool=sha(P89/'pool.json'),panelCode=sha(Path(__file__)),hues=HUES)
    save(D/'panel.json',out)
if __name__=='__main__':mk95()
