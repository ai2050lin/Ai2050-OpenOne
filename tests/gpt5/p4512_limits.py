"""Separate natural precision discrepancy and matched top choices from score fidelity."""
from p4512_response import *
LR=BASE12/'limits'
def limit_spec():
    return dict(input=file_sha(JD/'index.json'),plan='Diagnostic only. For E25 vs E27 compare next-token 11-color top among all 1360 x 4 donor arms. Count changed and stable endpoints only if both endpoint tops agree across both precisions. Candidate must match E27 in BOTH. Report ties separately. No correctness interpretation. Compare ten-score increments across precisions relative to native, including their residual discrepancies, and split by name. No new tuning.')
def assess_limits(q,log):
    checkjoint(q)
    z=np.load(JD/'scores.npz')
    choices=q['design']['colors'];prompts=testrows(q)
    y=np.stack([z[k][...,:11] for k in ['native','tail32']])
    top=y.argmax(-1);tie=(y==y.max(-1,keepdims=True)).sum(-1)>1
    # Exclude tied endpoints even if tie-breaking would agree.
    ok=(top[0]==top[1])&(~tie.any(0))
    valid=ok[:,1]&ok[:,3]
    change=valid&(top[0,:,1]!=top[0,:,3])
    same=valid&~change
    ids=np.load(T11/'donors.npy')
    rows=[];cases=[];metrics={};effects={}
    for i,k in enumerate(CONDITIONS):
        hit=ok[:,i]&(top[0,:,i]==top[0,:,3])
        mismatch=ok[:,i]&(top[0,:,i]!=top[0,:,3])
        rows.append(dict(test=k,valid=int(valid.sum()),changed=int(change.sum()),restore=int((hit&change).sum()),
            same=int(same.sum()),preserve=int((same&hit).sum()),extra=int((same&mismatch).sum()),uncertainSame=int((same&~ok[:,i]).sum()),
            ties=int(tie[:, :,i].any(0).sum()),uncertainChanged=int((change&~ok[:,i]).sum())))
    for i,p in enumerate(prompts):
        for b0 in range(4):
            h=ids[i,b0];d=prompts[h]
            def label(j):
                v=[choices[s] for s in top[:,i,j,b0]]
                return v[0] if ok[i,j,b0] else '/'.join(v)+('*' if tie[:,i,j,b0].any() else '')
            cases.append(dict(case=p['case_id']+'_'+str(b0),ix=i,arm=b0,noun=p['noun'],part=p['field'],donor=int(h),
                donorNoun=d['noun'],donorPart=d['field'],valid=bool(valid[i,b0]),changed=bool(change[i,b0]),
                **{k:label(j) for j,k in enumerate(CONDITIONS)}))
    log('top',1,3)
    for s,d in [('field',D12),('joint',JD)]:
        metrics[s]={};raw={}
        for key,j,a,space,whole,w in panels(d):
            if space!='ten':continue
            mode,rest=key.split('_',1)
            if mode=='native':raw[rest]=w;continue
            u=raw[rest];v=metrics[s][rest]={}
            for l,ix in ([(25,[('A',13),('PV',6),('V',4),('G36',10)]),(26,[('A',27),('PV',20),('V',18),('G36',24)])] if s=='field'
                          else [(2526,[(k,CONDITIONS.index(k)) for k in ['out2','out5','V','PV','card','profile']])]):
                b=1 if l==2526 else l-24;e=3 if l==2526 else b+1
                t=u[:,:,e]-u[:,:,b];x=w[:,:,e]-w[:,:,b]
                reg=v[str(l)]=dict(cross=float(score0(t,x)),rmsNative=float(np.sqrt(norm(t).mean())),
                      rmsTail=float(np.sqrt(norm(x).mean())),rmsGap=float(np.sqrt(norm(x-t).mean())))
                for tag,k in ix:
                    r=u[:,:,e]-u[:,:,k];a1=w[:,:,e]-w[:,:,k]
                    sumsq=lambda a:float(norm(a).sum()/norm(t).sum())
                    reg[tag]=dict(error=sumsq(r),tailErrorOnNativeScale=sumsq(a1),gap=sumsq(r-a1),
                        cross=sumsq(r)-sumsq(a1)-sumsq(r-a1),nameR=[float(score0(t[:,i::2],(t-r)[:,i::2])) for i in range(2)])
        log(s,2 if s=='field' else 3,3)
    return dict(choices=choices,top=rows,precision=metrics,tie_rule='ambiguous shown as native/tail, * marks any tie'),cases,rows
if __name__=='__main__':stage12(LR,assess_limits,limit_spec())
