from p4618_base import *
N=P/'p4619'
def verify19():
    check_write(N,12<<30)
    assert sha(L/'final.json')=='cd38aaf57fd184d8839571e638518f6ec2ecb6839d91f0dd5546fe3565744d76'
    a=read(Z/'seal.json')
    for src in [Z,J,L]:
        a.update(read(src/'final.json')['files'])
    for k,h in a.items():
        assert sha(ROOT/k)==h,k
        if 'model-' in k:print(time.strftime('%T'),k)
    a[str((N/'protocol.md').relative_to(ROOT))]=sha(N/'protocol.md')
    write(N/'seal.json',a)
if __name__=='__main__':verify19()
