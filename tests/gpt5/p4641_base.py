from p4639_base import *
Z=P/'p4641'
def prepare():
    check_write(Z,4<<30)
    assert not (Z/'seal.json').exists() and sha(M/'final.json')=='4302f0ff5f1dc6c53a56d21655da51cb14072cc36c19f5066c4922890f3edb95'
    for k,h in read(M/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    files=read(M/'seal.json')
    for k,h in files.items():
        if 'model-'in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    for p in [Z/'protocol.md',M/'final.json',Path(__file__),*Z.parent.parent.glob('p4639*.py')]:
        files[str(p.relative_to(ROOT))]=sha(p)
    write(Z/'seal.json',files)
def valid41(k):
    u=Z/k
    for p,h in read(u/'done.json').items():assert sha(u/p)==h,p
    return u
def run41(fn):
    old.L=Z
    log=s.log
    def monitor(x,y):
        t.cuda.empty_cache();log(x,y)
    s.log=monitor
    def run():
        for k,h in read(Z/'seal.json').items():
            if 'model-' not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f);p['scripts']={v.name:sha(v)for v in Z.parent.parent.glob('p4641*.py')};write(f,p)
        s.cols=read(B/'design.json')['cols'];s.init_scores()
        fn(read(M/'design.json')['rows'])
    old.start(run)
if __name__=='__main__':prepare()

