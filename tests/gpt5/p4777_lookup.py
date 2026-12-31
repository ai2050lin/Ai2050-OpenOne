"""Print actual receiver and cross-form donor records with natural/perturbed readings."""
from p4777_stats import *
def show(i,arm):
    assert 0<=i<len(rows)
    b=i//384*384
    p=np.load(part(b));r=i-b;h=j(arm)
    op=read(M/'arms.json')[arm]
    print(run,arm,op,'receiver',i,rows[i]['text'],sep='\n')
    if arm.startswith('early'):print('hs14 source',i^1)
    if op[3] in ['copy','transfer']:
        s=int(p['source'][h,r]);print('writer source',s,rows[s]['text'],sep='\n')
    for k in (0,h):
        v=p['option'][r,k];g=v[idx[i]];q=v[idx[i]^1]
        print(arms[k],words[idx[i]],g,words[idx[i]^1],q,'margin',g-q,'top3',p['ids'][r,k],p['logits'][r,k])
        print('B31',anchor,'gate',p['gate'][k,r],'up',p['up'][k,r],'product',p['z'][k,r])
if __name__=='__main__':show(int(sys.argv[1]),sys.argv[2])
