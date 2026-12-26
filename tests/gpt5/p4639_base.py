from p4638_base import *
import p4638_base as old
M=P/'p4639'
def prepare():
    check_write(M,7<<30)
    assert not (M/'seal.json').exists() and sha(L/'final.json')=='0a0c0ad02881e8723ec47960d4b3e8a47739cbfb5a9f0bbad6b62d8e3e587f49'
    for k,h in read(L/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    files=read(L/'seal.json')
    for k,h in files.items():
        if 'model-'in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda w:tok.encode(w).ids
    prev=read(L/'design.json')['rows'];fam={o['group']:o['train']for o in prev}
    prevIds={o['id']for o in prev}
    rr=[]
    for i,u in enumerate(read(D/'pool.json')):
        if u['k'] or len(u['names'])!=2:continue
        for form,name in enumerate(u['names']):
            for q,end in enumerate(['\nThe typical bloom colour is','\nPetal colour is usually']):
                a='Species record\n';ids=enc(a+name+end)
                assert enc(a)+enc(name)+enc(end)==ids and len(enc(name))+9==len(ids)<=22
                rr.append(dict(id=u['id'],group=u['family'],genus=u['genus'],train=fam[u['family']],gold=u['gold'],new=u['id'] not in prevIds,name=name,form=form,q=q,text=a+name+end,ids=ids,n=len(enc(name)),i=i))
    for k in ['id','group','name','genus']:assert not {o[k]for o in rr if o['train']}&{o[k]for o in rr if not o['train']}
    write(M/'design.json',dict(rows=rr))
    print(len(rr),Counter((o['train'],o['new'])for o in rr))
    for p in [M/'design.json',M/'protocol.md',D/'pool.json',L/'final.json',Path(__file__),*M.parent.parent.glob('p4638*.py')]:
        files[p.relative_to(ROOT).as_posix()]=sha(p)
    write(M/'seal.json',files)
def valid39(k):
    u=M/k
    for p,h in read(u/'done.json').items():assert sha(u/p)==h,p
    return u
def run39(fn):
    old.L=M
    log=s.log
    def monitor(x,y):
        t.cuda.empty_cache();log(x,y)
    s.log=monitor
    def run():
        for k,h in read(M/'seal.json').items():
            if 'model-' not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f);p['scripts']={v.name:sha(v)for v in M.parent.parent.glob('p4639*.py')};write(f,p)
        s.cols=read(B/'design.json')['cols'];s.init_scores()
        fn(read(M/'design.json')['rows'])
    old.start(run)
if __name__=='__main__':prepare()
