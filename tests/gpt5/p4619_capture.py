from p4619_probe import *
from collections import defaultdict
f=P/'plant_part_color_material_v1/upstream/data/NHNSW_2014_2/data.csv'
def build():
    check_write(N,1<<25)
    assert not (N/'lock.json').exists()
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    rr=[];prev=read(L/'rows.json')
    for i in test:
        for off,kind in [(0,'blossoms'),(404,'leaves')]:
            for j in range(4):
                r=prev[4*i+off+j]
                text=r['text'].rsplit('\n',1)[0]+'\nTypical hue of its '+kind+': "'
                ids=tok.encode(text).ids
                assert ids[:r['end']]==r['ids'][:r['end']]
                rr.append(dict(r,text=text,ids=ids))
    words=[' spring',' summer',' fall',' winter',' alternate',' opposite']
    ids=[tok.encode(w).ids for w in words]
    assert all(len(x)==1 for x in ids),ids
    vals=defaultdict(set)
    with f.open(encoding='utf-8-sig',newline='')as h:
        for line,r in enumerate(csv.DictReader(h),2):
            name=r['taxon_name'];gen=name.split()[0]
            if not re.fullmatch('[A-Z][a-z]+ [a-z-]+',name) or int(hashlib.sha256(('4582/'+gen).encode()).hexdigest()[:8],16)%5==0:continue
            vals[r['trait_name'],name].add(r['value'])
    for kind,labels,questions in [('flowering_time',4,['Flowering season','Typical season of bloom']),('leaf_phyllotaxis',2,['Leaf arrangement','Arrangement of leaves on the stem'])]:
        candidates=defaultdict(list)
        for (k,name),v in vals.items():
            if k!=kind or len(v)!=1:continue
            val=next(iter(v))
            if labels==4:
                if not re.fullmatch('[yn]{12}',val):continue
                ss={((j+1)//3+1)%4 for j,ch in enumerate(val) if ch=='y'}
                if len(ss)!=1:continue
                ans=ss.pop()
            else:
                if val not in ['alternate','opposite']:continue
                ans=int(val=='opposite')
            candidates[ans].append((name,val))
        print(kind,{i:len(candidates[i])for i in range(labels)})
        def add(n,a,v):
            for h,q in enumerate(questions):
                text='New South Wales, Australia.\nSpecies\n'+n+'\n'+q+':'
                rr.append(dict(kind=kind,text=text,ids=tok.encode(text).ids,name=n,answer=a,code=v,frame=h))
        add('Unknown',-1,'')
        for i in range(labels):
            for name,v in sorted(candidates[i],key=lambda x:hashlib.sha256(('4619'+x[0]).encode()).digest())[:120]:add(name,i,v)
    assert max(len(r['ids'])for r in rr)<=37
    write(N/'rows.json',rr);write(N/'words.json',dict(words=words,ids=ids))
    print(len(rr),max(len(r['ids'])for r in rr),ids)
    write(N/'lock.json',{str(u.relative_to(ROOT)):sha(u) for u in [N/'predict.npz',N/'rows.json',N/'words.json',f,f.with_name('metadata.yml'),*N.parent.parent.glob('p4619_*.py')]})
@t.no_grad()
def run():
    for k,h in read(N/'lock.json').items():assert sha(ROOT/k)==h
    rr=read(N/'rows.json');s.cols+=read(N/'words.json')['ids'];s.init_scores()
    x,last=engine.inputs([r['ids']for r in rr])
    for j in range(40):
        if j==19:np.save(s.out/'h19.npy',x[:408].cpu().numpy())
        if j in (8,19):np.save(s.out/f'attr{j}.npy',x[t.arange(408,len(x),device='cuda'),last[408:]].cpu().numpy())
        s.fwd(x,j,40)
        if j%2:s.log('capture B'+str(j),2*j+17)
    y=s.score(x,last).cpu().numpy()
    assert np.isfinite(y).all()
    np.save(s.out/'scores.npy',y)
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    else:start19(run)
