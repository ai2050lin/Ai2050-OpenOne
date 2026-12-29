from p4749_sources import *
past=R;R=P/'p4750'
if __name__=='__main__':
    check_write(R,14<<30);R.mkdir(exist_ok=True)
    hashes={}
    for d in [read(past/'verified.json'),read(past/'seal.json'),read(past/'final.json')['sha256']]:
        for k,v in d.items():
            if k in hashes:assert hashes[k]==v
            hashes[k]=v
    for i,(k,v)in enumerate(hashes.items()):
        if i%24==0:print(time.strftime('%T'),i,len(hashes),flush=True)
        assert sha(ROOT/k)==v,k
    write(R/'verified.json',hashes)
