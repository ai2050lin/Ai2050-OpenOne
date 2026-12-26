"""Local P4660 sources. New K/V counterfactuals from two existing panels."""
from p4659_base import *
O59=B
B=P/'p4660'
def folder(tag,step):
    return B/(tag[0]+str(step))
def check(folder):
    for k,h in read(folder/'done.json').items():
        assert sha(folder/k)==h,k
    return folder
def verify():
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'upstream.json').exists()
    previous=O59/'final.json'
    assert sha(previous)=='0b31baa214df2360283a9c92a87167efa6db153cad344e3383c5a0e7651a40ef'
    for k,h in read(previous)['files'].items():
        assert sha(ROOT/k)==h,k
    sources=read(O59/'seal.json')
    for k,h in sources.items():
        if 'model-' in k:print(time.strftime('%T'),k,flush=True)
        assert sha(ROOT/k)==h,k
    for p in [previous,Path(__file__),O59/'pairs.json',O59/'panel.json']:
        sources[str(p.relative_to(ROOT))]=sha(p)
    write(B/'upstream.json',sources)
if __name__=='__main__':verify()
