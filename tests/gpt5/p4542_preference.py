"""Test tracking of the other order's natural preferences without using them for the intervention."""
from p4542_base import *
from p4542_causal import ARMS
SPEC=dict(scope='Secondary after weak reference direction, no tuning, existing 658 alias pairs, both orders. Labels from clean other order of alias or scientific name, compare gold. Distinguish measurement of self-consistency from truth. Natural argmax of 11 color groups only, ties excluded. No label is used to generate or choose interventions.',
 decision='Mean reciprocal shift toward the peer color over pairs with distinct source predictions. Use equal genus, paired family bootstrap. Compare W on same and different references and other-name labels; controls rotate and wholeName. Positive across orders if both 95% lower positive, still not an identity result. Control for initial margin by matching the same recipient and colors for W and rotation. Retain all rows by provenance. Exposed data.')
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta'];s,_=grids(X)
    alt=np.zeros(len(X['f']),int);alt[s]=s[:,::-1,:]
    z=np.load(D/'causal/local/causal.npz');L=z['native'][...,:11].astype(float)
    n=np.arange(len(ix));second=n^2
    require(np.array_equal(win(L[:,0]),win(X['f'][ix])),'baseline')
    labels=dict(alias=win(L[second,0]),science=win(X['f'][alt[ix[second]]]),reference=m['gold'][ix])
    rows=[];cases=[]
    for o in (0,1):
        aa=np.flatnonzero((n<2996)&(m['register'][ix]==1)&(m['order'][ix]==o)).reshape(-1,2)
        require(len(aa)==658,'pool')
        for label,c in labels.items():
            ok=(c[aa]>=0).all(1)&(c[aa[:,0]]!=c[aa[:,1]])
            for pool,flag in [('all',n>=0),('primary',raw//8<413),('same',raw//8>=413)]:
                ab=aa[ok&flag[aa[:,0]]];a=ab[:,0]
                f=m['family'][ix[a]];ge=m['genus'][ix[a]]
                if len(set(f))<6:continue
                agg=group(f,ge)
                def contrast(y):return y[ab,c[ab^1]]-y[ab,c[ab]]
                base=contrast(L[:,0]);score={}
                for k in ('W','rotate','otherRescue','contextual','picked','V','wholeName'):
                    x=L[n^1,0] if k=='wholeName'else L[:,ARMS.index(k)]
                    score[k]=contrast(x)-base
                for tag,diff in score.items():
                    q=diff.mean(1);e=np.ones_like(q)
                    row=dict(order=o,source=label,pool=pool,n=len(a),genera=len(set(ge)),families=len(set(f)),arm=tag,both=int((diff>0).all(1).sum()))
                    ratios(row,agg,margin=(q,e),net=(q-score['rotate'].mean(1),e),pre=(-base.mean(1),e))
                    rows.append(row)
                if pool=='all':
                    for j,(u,v)in enumerate(ab):
                        cases.append(dict(source=label,order=o,A=ids[u],B=ids[v],colorA=c[u],colorB=c[v],preA=-base[j,0],preB=-base[j,1],
                                  **{k+str(a):x[j,a]for k,x in score.items()for a in (0,1)}))
    for k,x in [('preferred',rows),('pairs',cases)]:check41(d,k+'.csv',x,store)
if __name__=='__main__':
    calc(protocol('preference',SPEC,['causal','preference'],['direction']),run)
