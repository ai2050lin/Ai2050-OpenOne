"""Descriptive truth-table check on the original-correct, jointly damaged items."""
from p4616_analysis import *
from collections import Counter
def main():
    check_write(Z,1<<20)
    y=np.load(valid('late1')/'scores.npy')
    wrong=y.argmax(-1)!=g[test,None]
    cases=~wrong[0]&wrong[15]
    assert cases.sum()==57
    w=wrong[:,cases]
    assert (w[:,0]==wrong[:,np.where(cases)[0][0],np.where(cases)[1][0]]).all()
    counter=Counter();mon=[];lines=[]
    for j,(i,t) in enumerate(zip(*np.where(cases))):
        minimal=[a for a in range(16)if w[a,j] and not any(w[b,j] and b!=a and (b&a)==b for b in range(16))]
        mono=not any(w[a,j] and not w[b,j] and (a&b)==a for a in range(16) for b in range(16))
        mon.append(mono)
        key=','.join(map(str,minimal));counter[key]+=1
        lines.append(dict(index=int(test[i]*14+t+2),minimalMasks=minimal,monotone=mono))
    result=dict(cases=len(lines),allNo4Healthy=int((~w[[k for k in range(16)if not (k&4)]].any(0)).sum()),
            single4=int(w[4].sum()),jointOnly=int((~w[[1,2,4,8]].any(0)).sum()),nonmonotone=int(sum(not v for v in mon)),patterns=dict(counter))
    write(Z/'boundary.json',dict(summary=result,rows=lines));print(result)
if __name__=='__main__':main()
