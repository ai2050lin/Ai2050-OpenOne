from p4615_base import *
Z=P/'p4616'
orig=read(A/'panel.json')
fam=[p['family']for p in read(R/'qwen.json')['pairs']]
families=np.array([fam.index(p['family']) for p in orig['pairs']]);test=np.flatnonzero(families>=12)
slots=[0,6,1,7,4,10,12,14,13,15,2,8,5,11]
def rows():
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    rr=[]
    for i in range(101):
        for j in slots:
            r=orig['rows'][16*i+j]
            text='Entry\nIndex\n'+r['text'];ids=tok.encode(text).ids
            assert ids[4:]==r['ids']
            rr.append(dict(r,text=text,ids=ids,start=r['start']+4,end=r['end']+4,pair=i))
    return rr
def seal():
    check_write(Z,12<<30)
    assert not (Z/'seal.json').exists()
    out={}
    for d,h in [(T,'6ccc9ec53a405399441f39c6c79a83a97c0908fac89fcb154ecf511a71f2db47'),(A,'919a4ebca93fde2e26a9958ae267b404281131d85758a878386082c6a6a0ed29')]:
        assert sha(d/'final.json')==h
        out[str((d/'final.json').relative_to(ROOT))]=h
    for k,h in read(T/'seal.json').items():
        assert sha(ROOT/k)==h,k
        out[k]=h
        if 'model-' in k:print(time.strftime('%T'),k,flush=True)
    for d,files in [(T,['groups.json','trace1/trace.npz','locked.json']),(A,['panel.json','grad1/local/name0.npy','grad1/local/kernel.npy','grad1/local/base.npy'])]:
        for f in files:
            k=(d/f).relative_to(ROOT).as_posix();h=sha(d/f)
            assert h==read(d/'final.json')['files'][k],k
            out[k]=h
    write(Z/'rows.json',rows())
    for f in [Z/'rows.json',Z/'protocol.md',Path(__file__)]:
        out[str(f.relative_to(ROOT))]=sha(f)
    write(Z/'seal.json',out)
def valid(stage):
    d=Z/stage
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    return d
def launch16(fn):
    def start():
        for k,v in read(Z/'lock.json')['files'].items():assert sha(ROOT/k)==v,k
        p=read(s.out/'plan.json')
        p['code']={k.name:sha(k)for k in Path(__file__).parent.glob('p4616_*.py')}
        p['lock']=sha(Z/'lock.json')
        write(s.out/'plan.json',p)
        s.init_scores()
        fn(read(Z/'rows.json'))
    engine.B=Z
    engine.start(start)
if __name__=='__main__':seal()
