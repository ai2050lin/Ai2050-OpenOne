"""Post hoc specificity across the three frames; natural items are controls, not a population count."""
from p4513_test import *
from p4513_names import NR13
EX=BASE13/'reliability'
AUD13='d5636b529b9e32e3c34c32b96c6fe9cb6f58da6f2b41d056751acf7fdfd44483'
def rel_spec():
    need(file_sha(BASE13/'audit.json')==AUD13,'prior')
    return dict(audit=AUD13,question='Post hoc after observing alias loss. Is it also frame-fragile? Fixed name pair and organ, compare frame T changes (both donor and receiver prompts change) with within-frame alias changes. No new blind sample. C>.30 lower>0 as in name analysis, descriptive. Enumerate only 170 species. Check 11-group vs full-vocab and both modes for 6/6 natural flower references. Conditional on chosen grid; no proof model knows unseen plants.')
def calc(q,log):
    verify_new(q)
    z1=np.load(D13/'scores.npz');z3=np.load(FD13/'scores.npz')
    fs=[*FRAMES,'botany'];f=fam(q)
    gold=np.array([a['gold'] for a in testrows(q)[:680] if a['field']=='flower']).reshape(85,2,2)
    need(np.all(gold==gold[:,:1,:1]),'same')
    orig=np.concatenate([z1['native'][:,0,0],z3['native'][:,0,0]]).reshape(3,85,2,2,2,-1)[:,:,0]
    need(np.array_equal(orig[2,:,:,:,:15].reshape(340,15),np.load(FD13/'new.npy').reshape(85,2,4,16)[:,0,:,:15].reshape(340,15)),'unmodified')
    def winners(a):
        return np.where((a==a.max(-1,keepdims=True)).sum(-1)==1,a.argmax(-1),-1)
    full=grid.b.color(orig.reshape(-1,16),q).reshape(3,85,2,2)
    native=winners(orig[...,:11])
    tail=winners(np.concatenate([z1['tail32'][:,0,0],z3['tail32'][:,0,0]]).reshape(3,85,2,2,2,-1)[:,:,0])
    def tally(pass0):
        by=pass0.all((0,3));both=by.all(1)
        return dict(count=pass0.sum((1,2,3)).tolist(),names=pass0.sum((1,2)).tolist(),
            perNameAll=int(pass0.all(0).sum()),species=int(by.sum()),both=int(both.sum()),
            flowers={q['design']['colors'][i]:int((by&(gold[:,:,0]==i)).sum()) for i in np.unique(gold)})
    result=dict(natural=dict(group=tally(native==gold),full=tally(full==gold),robust=tally((native==gold)&(tail==gold)),
         majority=int((gold==9).sum()),whiteAnswers=(native==9).sum((1,2,3)).tolist()),panels={})
    rows=[];cases=[]
    for g in range(85):
        for r in range(2):
            rec=testrows(q)[8*g+2*r]
            words=lambda x:' '.join(['/'.join(q['design']['colors'][i] if i>=0 else '?' for i in v[g,r]) for v in x])
            cases.append(dict(case=rec['case_id'],family=f[g],taxon=rec['taxon'],alias=testrows(q)[8*g+2*r+1]['noun'],
                   reference=q['design']['colors'][gold[g,r,0]],group=words(native),full=words(full),tail=words(tail)))
    log('natural',1,3)
    old=read(NR13/'local'/'conclusion.json')['panels'];new=read(WR13/'local'/'conclusion.json')['panels']
    for n,m in enumerate(['native','tail32']):
        z=color(np.concatenate([z1[m],z3[m]])).reshape(3,85,2,4,32,4,-1)
        for p,o in enumerate(['flower','fruit']):
            for k,direction in enumerate(['first','last']):
                a=2*(k^p)
                y=z[:,:,k,:,:,a+1]-z[:,:,k,:,:,a]
                for code,lo,hi in [('T',1,3),('K',4,5)]:
                    u=np.stack([crossed(v,(lo,hi)) for v in y])
                    for kind,x in [('U',u[:,:,1]-u[:,:,0]),('S',u.mean(2))]:
                        label='_'.join([m,o,direction,code,kind])
                        reg=result['panels'][label]={}
                        for r,fr in enumerate(fs):
                            base='_'.join([m,fr,o,direction,'ten'])
                            orig0=old[base+'_'+code+'_'+kind] if r<2 else new[base][code+kind]
                            nr=norm(x[r]);rx=nr-.5*norm(x[r]-x[r,:,::-1])
                            dx=nr-.5*norm(x[r]-x[r,:,:,::-1])
                            eq(ratio(rx,nr,f),orig0['receiver']);eq(ratio(dx,nr,f),orig0['donor'])
                        for i,j in [(0,1),(0,2),(1,2)]:
                            trial=fs[i]+'_'+fs[j]
                            left=x[i];right=x[j]
                            cc=concord(q,left,right)
                            matched=concord(q,left[:,[0,1],[0,1]],right[:,[0,1],[0,1]])
                            alt=concord(q,left,right[:,::-1,::-1])
                            zero=norm(left)+norm(right)
                            gap=ratio(2*dot12(left,right-right[:,::-1,::-1]),zero,f)
                            reg[trial]=dict(C=cc,matched=matched,flipBoth=alt,gap=gap)
                            rows.append(dict(panel=label,test=trial,C=cc[0],low=cc[1],matched=matched[0],alias=alt[0],
                                    gain=gap[0],gainLow=gap[1],passed=cc[0]>.30 and cc[1]>0))
        log(m,n+2,3)
    return result,cases,rows
if __name__=='__main__':step13(EX,calc,rel_spec())
