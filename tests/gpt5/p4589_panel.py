from p4589_pool import *
def panel():
    setup()
    r=jsonread(D/'pool.json')['rows']
    g=[v for v in r if v['clean']and v['hits']==4]
    E=[v for v in g if v['exception']];F={z['family']for z in E}
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    used=set();triads=[]
    def rank(u,x):
        ls=[abs(len(k)-len(j))for k,j in zip(u['token'],x['token'])]
        return (-x['hits'],-x['original'],int(u['genus']!=x['genus']),int(u['family']!=x['family']),max(ls),sum(ls),-int(x['strong']),x['id'])
    for a in E:
        c=sorted([v for v in r if v['clean'] and v['genus']==a['genus']and v['gold']==a['ref']],key=lambda z:rank(a,z))
        w=sorted([v for v in g if v!=a and v['gold']==a['gold']],key=lambda z:(z['id']in used,*rank(a,z)))
        if not w:continue
        used.add(w[0]['id']);triads.append([a,c[0]if c else None,w[0]])
    need(len(triads)==26,'pairs')
    extra=[v for v in r if v['clean']and v['genus']in {a['genus']for a in E} and v['gold']in {a['ref']for a in E if a['genus']==v['genus']}]
    test={z['id']:z for z in [*E,*extra,*[x[2] for x in triads]]}
    families={a['family']for a in test.values()}
    batch=[v for v in r if v['clean']and v['family']not in families]
    train=sorted(batch,key=lambda z:(-int(z['hits']==4),hashlib.sha256(('p4589'+z['id']).encode()).digest()))[:160]
    tests=list(test.values())
    # Crossed name/template rows. Compare matched donor suffix at aligned query boundaries.
    frames=[('Plant specimen.\nName\n','\nTypical flower color: "'),('Field observations.\nSpecies\n','\nUsual blossom color: "')]
    rows=[]
    for j,zz in enumerate([train,tests]):
        rr=[]
        for i,a in enumerate(zz):
            for form,w in enumerate(a['names']):
                for k,(pre,suf)in enumerate(frames[:j+1]):
                    e=lambda x:tk.encode(x).ids
                    ids=e(pre+w+suf);t=a['token'][form];lo=len(e(pre));hi=lo+len(t)
                    need(ids==e(pre)+t+e(suf)and len(ids)-hi==7,(w,lo,len(e(suf))))
                    boundary=len(e(a['names'][0].split()[0]))
                    need(tk.decode(a['token'][0][:boundary])==a['names'][0].split()[0],'genus')
                    split=boundary if form==0 else round(boundary*len(t)/len(a['token'][0]))
                    rr.append(dict(id=a['id'],form=form,frame=k,ids=ids,start=lo,end=hi,split=max(1,min(len(t)-1,split)),item=i,text=pre+w+suf))
        rows.append(rr)
    triples=[[x['id'] if x else None for x in t]for t in triads]
    data=dict(train=train,test=tests,triples=triples,frames=frames,rows=rows,pool=sha(D/'pool.json'),screen=sha(D/'screen.md'))
    save(D/'panel.json',data)
    print([len(x)for x in rows],len(families),len(set(v['family'] for v in train)),Counter(x['hits']for x in train),Counter(len(x['ids'])-x['end'] for x in rows[1]),len(used),sum(t[1]is None for t in triples))
if __name__=='__main__':panel()
