from p4657_base import *
O57=B
B=P/'p4658'
code=Path(__file__).resolve().parent

def verify():
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    previous=O57/'final.json'
    assert sha(previous)=='a742b026dcaad4bed5cd0d19d6d35fb2acd2bf5c2c3161bc520f3a6a9417770b'
    for k,h in read(previous)['files'].items():
        assert sha(ROOT/k)==h,k
    upstream=read(O57/'seal.json')
    for k,h in upstream.items():
        print(time.strftime('%T'),k,flush=True)
        assert sha(ROOT/k)==h,k
    for f in [previous,Path(__file__),O57/'meta.json']:
        upstream[str(f.relative_to(ROOT))]=sha(f)
    write(B/'upstream.json',upstream)
if __name__=='__main__':verify()
