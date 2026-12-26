from p4658_base import *
O58=B
B=P/'p4659'

def verify59():
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    assert not (B/'upstream.json').exists()
    previous=O58/'final.json'
    assert sha(previous)=='738ac27a296fc4162ba418c9aee49b980950729d2d2e7cf371bb248d6997c492'
    for k,h in read(previous)['files'].items():
        assert sha(ROOT/k)==h,k
    upstream=read(O58/'seal.json')
    for k,h in upstream.items():
        print(time.strftime('%T'),k,flush=True)
        assert sha(ROOT/k)==h,k
    for file in [previous,Path(__file__),O58/'pairs.json',O58/'panel.json']:
        upstream[str(file.relative_to(ROOT))]=sha(file)
    write(B/'upstream.json',upstream)
if __name__=='__main__':verify59()
