"""Post-hoc paired comparison within each correctly solved schedule by last-label congruence."""
from p4784_stats import *
def main():
    out=[]
    arms=read(C/'arms.json')
    cases=[json.loads(line)for line in (R/'case_results.jsonl').open(encoding='utf8')]
    for code in [0,1]:
      for wd in [0,1]:
        for p in [0,1]:
            a=np.array([i for i,v in enumerate(cases)if v['causalResult']and v['causalResult']['valid'] and
              (v['policy']>0)==code and v['dual']==wd and v['pattern']==p and v['series'][-1]==v['topic']])
            if not len(a):continue
            def calc(ix):
                opt=np.array([cases[i]['causalResult']['options']for i in ix])
                n=np.arange(len(ix));t=idx[ix]
                m=opt[n,:,t]-opt[n,:,t^1]
                return m[:,:1]-m
            same=calc(a);diff=calc(a^1)
            for k in ['off8','off24','off27','offPair','opposite8','wrongPair']+(['swap24','swap27','swapPair','samePair']if code else []):
                ix=arms.index(k);s=slot[a];v,l,h=ci(diff[:,ix]-same[:,ix],s)
                out.append(dict(code=code,dual=wd,pattern=p,arm=k,pairs=len(a),frames=len(set(s)),sameLoss=ci(same[:,ix],s)[0],
                    differentLoss=ci(diff[:,ix],s)[0],difference=v,lo=l,hi=h))
    table('lastEffect.csv',out)
if __name__=='__main__':main()
