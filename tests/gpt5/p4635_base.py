from p4634_score import *
from p4633_path import jvp
J=P/'p4635'
def seal35():
    check_write(J,12<<30)
    assert not (J/'seal.json').exists()
    assert sha(F/'final.json')=='165d2dd809f0e851e4720a0bbeacf1b700e72d657fb116efaa91d79b05116453'
    for k,h in read(F/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    p=read(D/'pool.json');a,b=[collect(k,p)for k in ['screen1','confirm1']]
    ix=sorted(i for i in b if p[i]['k']==0 and all(ok(d[i],p[i],len(p[i]['names'])-1)for d in (a,b)))
    refs=[next(o for o in p if not o['k']and o['id']==c)for c in ['ACFI','ACCL3']]
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda w:tok.encode(w).ids
    u,v='Plant index\n','\nUsually the flower colour is'
    assert len(enc(u))==3
    def item(o,f):
        name=o['names'][f];ids=enc(u+name+v)
        assert ids==enc(u)+enc(name)+enc(v)and len(ids)<=22
        return dict(name=name,text=u+name+v,ids=ids,n=len(enc(name)),id=o['id'],gold=o['gold'],form=f,genus=o['genus'],group=o['family'])
    rows=[];by={}
    for i in ix:
        o=p[i];by[i]=len(rows)
        for f in range(len(o['names'])):
            h=item(o,f);h['i']=i
            h['train']=o['family']!='Asteraceae'and int(hashlib.sha256(('4635'+o['family']).encode()).hexdigest()[:8],16)%2==0
            rows.append(h)
    pp=[[by[j]for j in q['ids']]for q in read(D/'facts.json')['facts']if q['tag']=='011']
    print(len(rows),len(pp),len(ix),Counter(o['train']for o in rows),[len(set(o['group']for o in rows if o['train']==x))for x in [True,False]])
    assert len(pp)==159 and len(rows)==484
    write(J/'design.json',dict(rows=rows,refs=[item(o,0)for o in refs],pairs=pp))
    files=read(F/'seal.json')
    for path in [J/'design.json',J/'protocol.md',Path(__file__),F/'final.json',F/'seal.json',D/'facts.json',D/'pool.json',*[D/k/f for k in ('screen1','confirm1')for f in ('idx.json','y.npy','done.json')],*[Path(__file__).with_name(k)for k in ['p4633_path.py','p4634_score.py','p4634_base.py','p4632_facts.py','p4609_stream.py','p4612_base.py']]]:
        files[str(path.relative_to(ROOT))]=sha(path)
    for k,h in files.items():
        if 'model-'in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    write(J/'seal.json',files)
def launch35(fn):
    def run():
        for k,h in read(J/'seal.json').items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f);p['scripts']={v.name:sha(v)for v in J.parent.parent.glob('p4635*.py')};write(f,p)
        s.cols=read(B/'design.json')['cols'];s.init_scores();fn(read(J/'design.json'))
    engine.B=J;engine.start(run)
def done(stage):
    p=J/stage
    for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    return p
def inp(rr):
    x,last=engine.inputs([o['ids']for o in rr]+[[0]*22])
    assert s.W==22
    return x[:-1],last[:-1]
def mask35(rr):
    n=t.tensor([o['n']for o in rr],device='cuda')
    i=t.arange(s.W,device='cuda')[None,:]
    return (i>=3)&(i<n[:,None]+3)
if __name__=='__main__':seal35()
