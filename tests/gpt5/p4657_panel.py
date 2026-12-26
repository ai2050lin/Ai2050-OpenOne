from p4657_base import *
import re,collections,hashlib
names=Path(__file__).with_name('p4657_names.txt')
def prepare():
    check_write(B,12<<30)
    assert not (B/'seal.json').exists()
    stamp=read(B/'upstream.json')
    ts=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in (Q,G)]
    def norm(i):
        a=qual['items'][i]
        return dict(names=a['names'][:2],gold=a['gold'],index=i)
    known={n for a in qual['items']for n in a['names'][:2]}
    source={v['noun']:v for v in map(json.loads,vg.read_text('utf8').splitlines())if v['frame']==0 and not v['lexical'] and v['noun']not in known}
    cal=np.load(O55/'q1/cal.npz')['ii'].tolist()
    assert len(cal)==90 and not set(cal)&set(ids)
    train=[dict(norm(i),panel='daily')for i in cal]
    test=[dict(norm(i),panel='legacy',group='old'+str(j))for i,j in zip(ids,g)]
    def length(a):
        return tuple(len(t.encode(n,add_special_tokens=False).ids)for n in a['names']for t in ts)
    def order(a):return hashlib.sha256(('P4657'+a['names'][0]).encode()).hexdigest()
    pool=[]
    for line in names.read_text('utf8').splitlines():
        cat,*words=line.split()
        for pair in words:
            n=re.match('[a-z]+',pair)[0];zh=pair[len(n):]
            if n not in source or zh in known or any(c in zh for c in '红黄绿蓝白黑灰紫橙粉棕'):continue
            v=source[n]
            if max(v['label'])<.47:continue
            pool.append(dict(group=cat,names=[n,zh],panel='daily',id=v['id'],source=v['source'],agreement=max(v['label']),gold=colors.index(v['expected'])))
    used=set()
    for key,data in [('daily',pool),('plant',[dict(a,panel='plant',group=a['genus'])for a in read(plants)])]:
        by=collections.defaultdict(list)
        for a in sorted(data,key=order):
            by[a['group'],a['gold'],length(a)].append(a)
        for (c,y,l),aa in by.items():
            for i in range(0,len(aa)-1,2):
                if key=='plant'and c in used:break
                if {a['names'][0] for a in aa[i:i+2]} in ({'pillar','column'},{'road','street'}):continue
                test.extend(aa[i:i+2]);used.add(c)
        print(key,len(data),len(test),len(used))
    for a in sorted(data,key=order):
        if a['group']not in used:
            train.append(a);used.add(a['group'])
            if len(train)==162:break
    assert len(train)==162
    print([(a['names'],colors[a['gold']])for a in test if a['panel']=='daily'])
    for j in range(2):
        n=[a['names'][j]for a in train+test];assert len(set(n))==len(n)
    write(B/'meta.json',dict(train=train,test=test))
    files=[B/'protocol.md',Path(__file__),names,B/'meta.json',O55/'q1/cal.npz',B/'upstream.json']
    for tg,t in zip(tags,ts):
        rr=[]
        for batch,nf in [(train,4),(test,2)]:
            for j in range(2):
                for i,a in enumerate(batch):
                    pl=a['panel']=='plant'
                    for k in range(nf):
                        r=encode(t,('Plant'if pl else 'Item')+':\n',a['names'][j],'\n'+['The','Its'][k//2]+[' typical',' usual'][k%2]+(' flower'if pl else '')+' color is')
                        rr.append(r)
                        if k%2:
                            ar=np.array(rr[-2]['ids']);assert np.where(ar!=r['ids'])[0].tolist()==[len(ar)-3-pl]
                        if batch is test and i%2 and i>=38:
                            m=rr[-3];assert m['start']==r['start'] and m['end']==r['end'] and m['ids'][m['end']:]==r['ids'][r['end']:]
        print(tg,len(rr),max(len(r['ids'])for r in rr))
        write(B/(tg+'.json'),rr);files.append(B/(tg+'.json'))
    for p in files:stamp[str(p.relative_to(ROOT))]=sha(p)
    write(B/'seal.json',stamp)
if __name__=='__main__':prepare()
