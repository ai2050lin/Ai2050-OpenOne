"""Lower bounds on the number of incompatible answers by exhaustive partition of the color vocabulary."""
import p4524_base
from p4537_bound import *
COST37=dict(main=SPEC37['diagnosis'],cost='Per group, an optimistic scorer chooses one nonempty proper subset S of 11 for the left and its complement for the right. Cost is the total number of queries for which no supported color is in its side. Enumerate 2046 partitions. Also require c in S and d outside S. Exact for free and anchored arbitrary disjoint sets as extending a partial partition cannot hurt. Each group optimizes independently. These are lower bounds on incompatible queries, not numbers of edits.',
 witness='A color forced by a singleton support on both sides prevents any disjoint cover. Count each forced conflict once per group regardless of repetition. Count white and yellow separately and all ties. Compare the actual subsets of name and question orders, never mix these controls with the primary four prompts.')
def cost37(Z,frames,log):
    cuts=np.arange(1,ALL37,dtype=np.int32)
    penalty=np.zeros((len(Z),len(cuts)),np.uint8)
    for col in Z.T:penalty+=(col[:,None]&cuts)==0
    m=panel28(M34);gold=1<<m['gold'];g=m['gen'];f=m['family'];white=bit37('white');yellow=bit37('yellow')
    box={};rows=[];cases=[]
    forced=np.bitwise_or.reduce(np.where((Z&(Z-1))==0,Z,0),1)
    for h,(scope,(a,l))in enumerate(frames.items()):
        i=a[:,0];j=a[:,l];x=gold[i];y=gold[j];b=len(i)
        common=np.bitwise_or.reduce(forced[a[:,:l]],1)&np.bitwise_or.reduce(forced[a[:,l:]],1)
        bad=(Z[a]==0).any((1,2));both=common>0
        lo=np.empty(b,np.uint8);anchor=lo.copy()
        for start in range(0,b,800):
            t=slice(start,start+800);aa=a[t]
            M=sum(penalty[aa[:,offset]] if offset<l else penalty[aa[:,offset],::-1]for offset in range(a.shape[1]))
            lo[t]=M.min(1)
            M[(cuts&x[t,None]==0)|(cuts&y[t,None]!=0)]=255
            anchor[t]=M.min(1)
        need((lo<=anchor).all()and ((lo>0)|(~bad&~both)).all(),'cost')
        leftHits=(Z[a[:,:l]]&x[:,None,None])!=0;rightHits=(Z[a[:,l:]]&y[:,None,None])!=0
        wrong=a.shape[1]*Z.shape[1]-leftHits.sum((1,2))-rightHits.sum((1,2))
        need((anchor<=wrong).all(),'relaxation')
        box[scope]=np.stack([wrong,anchor,lo,common,bad],1)
        row=dict(scope=scope,n=b,questions=a.shape[1]*Z.shape[1],missing=int(bad.sum()),shared=int(both.sum()),
            sharedWhite=int((common&white>0).sum()),sharedYellow=int((common&yellow>0).sum()),other=int((common&~(white|yellow)>0).sum()),
            uniqueMissing=int((bad&~both).sum()),both=int((bad&both).sum()),remaining=int((~bad&~both&(lo>0)).sum()))
        for key,e in [('wrong',wrong),('anchored',anchor),('free',lo)]:
            row[key]=float(e.mean());row[key+'Median']=float(np.median(e));row[key+'Zero']=int((e==0).sum())
            row[key+'GenusMean']=float(np.mean([e[g[i]==u].mean()for u in np.unique(g[i])]))
        rows.append(row)
        for hue in inv.HUES:
            used=common&bit37(hue)>0
            cases.append(dict(scope=scope,hue=hue,forced=int(used.sum()),only=int((common==bit37(hue)).sum()),genera=len(set(g[i[used]])),families=len(set(f[i[used]]))))
        log(scope,h+1,len(frames))
    return box,cases,rows
def contrast37(q,log):
    t=prompts37();frames=frames37();archive={};cases=[];rows=[]
    refs=panel28(B37)
    for label in ['bound','freePrefix']:
        b,c,r=cost37(t[label],frames,log)
        for name,z in b.items():
            old=refs[name+label]
            need(np.array_equal(z[:,2]==0,old[:,0]<12)and np.array_equal(z[:,1]==0,old[:,1]<12),'disjoint feasible')
            archive[label+name]=z
        rows.extend([dict(method=label,**v)for v in r]);cases.extend([dict(method=label,**v)for v in c])
    archive20(C37,**archive)
    return dict(plan=COST37,columns=['reference misses','label retaining minimum','free minimum','shared singleton mask','has missing'],
        note='Rows count overlapping groups. Per-genus mean within raw groups is descriptive, not P4536 item-balanced. Counted minimum per group, not across groups simultaneously.'),cases,rows
if __name__=='__main__':stage37(C37,contrast37,COST37,[B37,T37],['p4537_bound.py','p4537_tokens.py'])
