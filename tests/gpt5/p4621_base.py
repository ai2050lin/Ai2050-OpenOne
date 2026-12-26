from p4620_geometry import *
import hashlib
C=P/'p4621'
def start21(fn):
    def wrapper():
        f=s.out/'plan.json';p=read(f)
        p['code21']={u.name:sha(u)for u in C.parent.parent.glob('p4621_*.py')}
        write(f,p)
        s.cols+=read(N/'words.json')['ids'][-2:];s.init_scores()
        assert len(s.cols)==13
        fn(read(B/'rows.json'))
    engine.B=C;engine.start(wrapper)
def setup():
    check_write(C,15<<30)
    assert not (C/'seal.json').exists()
    assert sha(B/'final.json')=='74235cf193cdd06a02d0b1b3e96a0e5241523a784a0f7eb91c160e3560a9bbb5'
    items={**read(B/'seal.json'),**read(B/'final.json')['files']}
    for k,h in items.items():
        assert sha(ROOT/k)==h,k
        if 'model-' in k:print(time.strftime('%T'),k)
    panel=[]
    for i in test:
        key=lambda j:hashlib.sha256(('4621/%d/%s'%(i,j)).encode()).digest()
        fs=sorted(set(families[test])-{families[i]},key=key)
        ext=[int(min(test[families[test]==f],key=key))for f in fs[:4]]
        pool=[int(j)for j in test if families[j] in fs[4:]]
        panel.append(dict(index=int(i),hold=ext,pool=pool))
    write(C/'panel.json',panel)
    for f in [C/'protocol.md',C/'panel.json',B/'final.json',Path(__file__)]:
        items[str(f.relative_to(ROOT))]=sha(f)
    write(C/'seal.json',items)
if __name__=='__main__':setup()
