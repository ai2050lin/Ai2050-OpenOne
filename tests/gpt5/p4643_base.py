from p4642_forecast import *
W=P/'p4643'
def prepare43():
    check_write(W,3<<30)
    assert not (W/'seal.json').exists()
    assert sha(A/'final.json')=='d3d7098edc539144ff0f2b97b906244a7a19e4bc05bbd9aa6b39683abc1c02bb'
    files=read(A/'seal.json')
    files.update(read(A/'final.json')['files'])
    for k,h in files.items():
        if 'model-' in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    for p in [W/'protocol.md',Path(__file__),A/'final.json']:files[str(p.relative_to(ROOT))]=sha(p)
    write(W/'seal.json',files)
    print(mem())
def launch43(fn):
    old.L=W
    log=s.log
    def monitor(x,y):
        t.cuda.empty_cache();log(x+' rss-free-commitMiB='+str(mem()),y)
    s.log=monitor
    def run():
        for k,h in read(W/'seal.json').items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f);p['scripts']={v.name:sha(v)for v in W.parent.parent.glob('p4643*.py')};write(f,p)
        assert len(s.cols)==11 and s.cols==read(R/(s.tag+'.json'))['colors']
        s.init_scores();fn(read(A/'panel.json'))
    old.start(run)
def verified(k):
    p=W/k
    for f,h in read(p/'done.json').items():assert sha(p/f)==h
    return p
if __name__=='__main__':prepare43()
