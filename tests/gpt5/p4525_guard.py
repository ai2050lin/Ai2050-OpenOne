"""Frozen 64 external probes on all fresh questions. Non-target response only."""
import p4524_base
from p4525_behavior import *
F25=R25/'guard'

def guard25(q,log):
    m,fields,z,y,w,f,masks=data25(q)
    A=np.load(AUX23/'local/panel.npz');ii=A['ids'];n=len(ii)
    bank=[v for v in ref15()if v['screen']]
    old=[bank[i]for i in ii];r=m['a']
    need(n==64 and not {v['code']for v in old}&{v['code']for v in r},'all non-targets')
    V={}
    for key,l,pos in [('name12',12,0),('answer34',34,3)]:
        X=unit23(B17(np.load(D25/f'hs{l}.npy')[:,pos]).astype(float))
        V[key]=(A[key+'_W']@X.T).reshape(n,len(r),2,2)
    V['product']=V['name12']*V['answer34']
    log('project',1,3)
    oldq=read(DG/'questions.json')
    end=np.zeros((n,len(r),2),int)
    for i,h in enumerate(ii):
        names=[seq24(oldq[4*h+k])for k in (0,1)]
        words=set(names[0]+names[1]);last={a[-1] for a in names}
        for j,row in enumerate(r):
            for t in range(2):
                y0=seq24(fields[j*4+t*2])
                end[i,j,t]=2 if y0[-1] in last else int(bool(words&set(y0)))
    log('lexical groups',2,3)
    cases=[];summary=[];out={}
    for key,M in V.items():
        rows=[v for v in readcsv16(S24) if v['method']==key]
        need([x['taxon']for x in rows]==[x['taxon']for x in old],'identity')
        peak=abs(M).max((2,3));ex=peak>.10;top=abs(M).reshape(n,-1).argmax(1)
        seen=0;passes=[];stronger=0
        for i,(x,p)in enumerate(zip(rows,top)):
            j,k,t=np.unravel_index(p,M.shape[1:])
            over=bool(ex[i].any());before=x['availablePass']=='True'
            if before:seen+=1
            if before and not over:passes.append(x['taxon'])
            if peak[i,j]>float(x['totalMax']):stronger+=1
            cases.append(dict(method=key,taxon=x['taxon'],ownAlias=x['synonym'],previous=before,oldPeak=x['totalMax'],
                freshPeak=float(peak[i,j]),offender=r[j]['taxon'],label=r[j][['taxon','alias'][k]],order=['NP','PN'][t],
                sameTerminal=bool(end[i,j,k]==2),count=int(ex[i].sum()),stillPass=bool(before and not over)))
        out[key]=dict(exposed=n*len(r),violations=int(ex.sum()),probes=int(ex.any(1).sum()),oldSurvivors=seen,
                increases=stronger,surviveAll=passes)
        for c in range(3):
            U=end==c;P=abs(M).max(3)
            summary.append(dict(method=key,overlap=['none','some','terminal'][c],comparisons=int(U.sum()),exceed=int(((P>.1)&U).sum())))
    archive20(F25,**V,end=end)
    log('summary',3,3)
    return dict(out=out,limit='Diagnostic on new negatives only. One species is counted once per selector for main counts; by token stratum each name is counted separately, max over orders. No weight damage measured.'),cases,summary

if __name__=='__main__':
    stage25(F25,guard25,'Prospective new background for unchanged external P4523 selectors as challenged in P4524, both names x orders. Preserve old acceptance and .10 absolute ceiling. Include all 583 regardless of accuracy. Check ID and empirical terminal overlap per actual name.',[N25,G25,V25],['p4525_capture.py','p4525_behavior.py'])
