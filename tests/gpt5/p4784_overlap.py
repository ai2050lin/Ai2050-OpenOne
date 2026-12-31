"""Check per-case overlap instead of comparing two marginal totals."""
from p4784_stats import *
def main():
    out=[]
    rec=[json.loads(i)for i in (R/'case_results.jsonl').open()]
    for d in (0,1):
        for code in (0,1):
            for k in ['off8','opposite8','off24','off27','offPair','lockPair','partnerPair']+(['swapPair','samePair','swap24','swap27']if code else []):
                a=[r for r in rec if bool(r['policy'])==code and r['dual']==d and r['causalResult']and r['causalResult']['valid']]
                if not a:continue
                j=a[0]['causalResult']['arms'].index(k)
                flip={r['row']for r in a if r['causalResult']['up'][j]*r['causalResult']['up'][0]<0}
                loss={r['row']for r in a if not r['causalResult']['correct'][j]}
                out.append(dict(dual=d,code=code,arm=k,n=len(a),upFlip=len(flip),loss=len(loss),both=len(flip&loss),
                    lossWithoutFlip=len(loss-flip),flipWithoutLoss=len(flip-loss),bothIDs=' '.join(map(str,sorted(flip&loss)))))
    table('overlap.csv',out)
if __name__=='__main__':main()
