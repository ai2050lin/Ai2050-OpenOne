"""Secondary behavioral check for following the previous label, before the success filter."""
from p4784_stats import *
def main():
    top=original()['ids'][:,0]
    prev=np.array([r['series'][-1]==r['topic']if r['examples']else False for r in rows])
    out=[]
    for code in [0,1]:
        for wd in [0,1]:
            for kind in [0,1]:
                ix=a[(examples==1)&(dual==wd)&((policy>0)==code)&(pat==kind)]
                assert len(ix)==2*prev[ix].sum()
                hit=top[ix]==tok[idx[ix]]
                follows=np.where(prev[ix],hit,~hit)
                assert (hit|(top[ix]==tok[idx[ix]^1])).all()
                v,l,h=ci(follows*1.,slot[ix])
                out.append(dict(code=code,dual=wd,pattern=kind,n=len(ix),sameTarget=int(prev[ix].sum()),
                   strict=int(hit.sum()),followLast=int(follows.sum()),oppositeLast=int((~follows).sum()),
                   followRate=v,lo=l,hi=h,correctSame=int(hit[prev[ix]].sum()),correctDifferent=int(hit[~prev[ix]].sum())))
    table('lastLabel.csv',out)
if __name__=='__main__':main()
