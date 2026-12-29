from p4752_panel import *
import json
old=R
R=P/'p4753'
if __name__=='__main__':
    check_write(R,10<<30);R.mkdir(exist_ok=True)
    hashes={**read(old/'verified.json'),**read(old/'final.json')['sha256']}
    for i,(k,h)in enumerate(hashes.items()):
        if i%10==0 or i<38:print(time.strftime('%T'),i+1,len(hashes),k,flush=True)
        assert sha(ROOT/k)==h,k
    write(R/'verified.json',hashes)
