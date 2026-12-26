from p4632_jet import *
E=P/'p4633'
def seal():
    check_write(E,12<<30)
    assert not (E/'seal.json').exists()
    assert sha(D/'final.json')=='be4cbdaf0ead9693f879f7d792820408b1b11a8d8411916ec70feb18e620aff5'
    for k,h in read(D/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    files=read(D/'seal.json')
    for path in [E/'protocol.md',Path(__file__),D/'final.json',D/'seal.json',Path(__file__).with_name('p4632_jet.py'),B/'early1/n0.npy',B/'early1/done.json',B/'test1/y.npy']:
        files[str(path.relative_to(ROOT))]=sha(path)
    assert sha(B/'early1/n0.npy')==read(B/'early1/done.json')['n0.npy']
    for k,h in files.items():
        if 'model-'in k:print(time.strftime('%T'),k)
        assert sha(ROOT/k)==h,k
    write(E/'seal.json',files)
def launch(fn):
    def run():
        for k,h in read(E/'seal.json').items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
        f=s.out/'plan.json';p=read(f)
        p['scripts']={v.name:sha(v)for v in E.parent.parent.glob('p4633*.py')};write(f,p)
        s.cols=read(B/'design.json')['cols'];s.init_scores();fn()
    engine.B=E;engine.start(run)
def valid33(stage):
    f=E/stage
    for k,h in read(f/'done.json').items():assert sha(f/k)==h
    return f
if __name__=='__main__':seal()
