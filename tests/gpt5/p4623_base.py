from p4622_base import *
from p4623_pool import V,key,source,old
prefix='Guide\nRecord\nPlant profile.\nName\n'
def main():
    check_write(V,14<<30);assert not (V/'seal.json').exists()
    assert sha(U/'final.json')=='3865bcf7367d2651b12ec0bbc95309d06bfc5b6d4578f13fe455df170482ef0a'
    entries={**read(U/'seal.json'),**read(U/'final.json')['files']}
    for k,h in entries.items():
        assert sha(ROOT/k)==h,k
        if 'model-' in k:print(time.strftime('%T'),k)
    for path in [V/'protocol.md',V/'pool.json',U/'final.json',source,old,Path(__file__),Path(__file__).with_name('p4623_pool.py')]:entries[str(path.relative_to(ROOT))]=sha(path)
    write(V/'seal.json',entries)
def start23(fn):
    def wrap():
        d=read(s.out/'plan.json');d['code23']={p.name:sha(p)for p in V.parent.parent.glob('p4623_*.py')}
        write(s.out/'plan.json',d)
        s.cols+=read(N/'words.json')['ids'][-2:];s.init_scores()
        fn()
    engine.B=V;engine.start(wrap)
def checked23(tag):
    d=V/tag
    assert read(d/'plan.json')['seal']==sha(V/'seal.json')
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    return d
@t.no_grad()
def screen():
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    rr=[tok.encode(prefix+n+'\nFlower color: "').ids for u in read(V/'pool.json')for n in u['names']]
    x,last=engine.inputs(rr)
    for j in range(40):
        s.fwd(x,j,40)
        if j%2==1:s.log('q5 B'+str(j),int(2.45*(j+1)))
    vals=s.score(x,last).cpu().numpy()
    assert np.isfinite(vals).all()
    np.save(s.out/'scores.npy',vals.reshape(-1,2,13))
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:start23(screen)
