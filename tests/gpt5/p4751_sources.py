from p4750_sources import *
old50=R;R=P/'p4751'
if __name__=='__main__':
    check_write(R,14<<30);R.mkdir(exist_ok=True)
    hashes={}
    for d in [read(old50/'verified.json'),read(old50/'seal.json'),read(old50/'final.json')['sha256']]:
        for k,v in d.items():
            if k in hashes:assert hashes[k]==v
            hashes[k]=v
    for i,(k,v)in enumerate(hashes.items()):
        if i%24==0:print(time.strftime('%T'),i,len(hashes),flush=True)
        assert sha(ROOT/k)==v,k
    write(R/'verified.json',hashes)
