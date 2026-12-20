"""Account for the double-centering effect without choosing a new subset of sites."""
import p4524_base
from p4528_base import *
from math import comb
def allocate28(q,log):
    f=panel28(F28);X=f['centered'];offset=f['bias'];S=X.sum(0);d=panel28(D28)
    groups=[('A',np.arange(895)),('B',np.arange(895,1776)),('full',np.arange(1776))]
    control={k:unique28(area28(S,ids))for k,ids in groups}
    shifts=np.array([[(mask>>k)&1 for k in range(6)]for mask in range(64)])
    rows=[];summary=[];pan={};report={}
    hist={k:[]for k,_ in groups}
    for j,v in enumerate(shifts):
        # one indicates a background subtracted. The common scalar is irrelevant to rank.
        B=offset[v==0].sum(0);R=S+B[:,0,:,None]+B[:,1,None,:]
        for tag,a in groups:
            y=unique28(R if tag=='full'else area28(R,a))
            hist[tag].append(y)
            rows.append(dict(roster=tag,mask=j,hits=int(y.sum()),**{k:t for k,t in zip(LABEL28,v)}))
        if j%10==0:log('subsets',j+1,70)
    phi=np.zeros((6,64))
    for k in range(6):
        for j in range(64):
            if not shifts[j,k]:
                alpha=1/(6*comb(5,int(shifts[j].sum())))
                phi[k,j]-=alpha;phi[k,j+2**k]+=alpha
    for tag,a in groups:
        H=np.stack(hist[tag]);need(np.array_equal(H[-1],control[tag]),'all centered')
        attribution=phi@H
        need(np.max(abs(attribution.sum(0)-(H[-1].astype(float)-H[0])))<1.e-10,'efficiency')
        pan[tag+'_hits']=H;pan[tag+'_phi']=attribution
        report[tag]=[int(H[0].sum()),int(H[-1].sum())]
    need(report['A']==[9,74],'reference')
    pan['bits']=shifts
    for k,key in enumerate(LABEL28):
        U=S-X[k];yes=unique28(U)
        pan[key+'_drop']=yes
        for tag,a in groups:
            H=pan[tag+'_hits'];base=H[-1]
            new=yes if tag=='full'else unique28(area28(U,a))
            lost=0;retained=0
            if tag!='full':
                lost=int((yes[a]&d[tag+'_lost']).sum())
                retained=int((yes[a]&d[tag+'_base']&~d[tag+'_lost']).sum())
            summary.append(dict(roster=tag,block=key,biasShapley=float(pan[tag+'_phi'][k].sum()),
                 alone=int(H[1<<k].sum()),skipBias=int(H[63-(1<<k)].sum()),dropTotal=int(new.sum()),dropLoss=int((base&~new).sum()),
                 dropAdded=int((~base&new).sum()),lostRecoveredOnFull=lost if tag!='full' else None,
                 originalRetainedOnFull=retained if tag!='full'else None))
        log(key,65+k,70)
    archive20(A28,**pan)
    return dict(report=report,limit='Exact across the 64 possible choices to remove row/column offsets, no choice used as new model. Drop removes a whole centered term, a different operation. Rerank the full catalog for each. This is not neuron ablation.'),rows,summary
if __name__=='__main__':
    stage28(A28,allocate28,SPEC28['allocation'],[F28,D28])
