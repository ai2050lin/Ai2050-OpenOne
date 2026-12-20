"""Secondary mean shift control. Train on pilot NP2 only, evaluate on fixed main species."""
from p4540_check import *
BR=R/'mean'
DESIGN=dict(question='After registering opposite net changes for pilot/eval, test how much a common 11-group shift can reproduce. No item, query or reference as selector. No improvement claim or dosage search. Estimate exactly the average centered change on all 736 pilot taxon NP2 without enrollment examples. Transfer unchanged to 796 main species with other register and order controls.',
 metrics='Compare absolute match to post-intervention 11-group choice, baseline, changed-only fidelity, white choices, registration hit rate, and vector recovery vs no shift, with paired whole family intervals. Grouped answer is not generation. Pilot and evaluation are historical.')
def mean40(write):
    if write:
        BR.mkdir();save(BR/'design.json',DESIGN)
    require(read(BR/'design.json')==DESIGN,'comparison')
    P=getdata('pilot');E=getdata('eval')
    sel=(np.arange(len(P['r']))>=12)&(P['meta']['register']==0)
    require(sel.sum()==736,'train')
    m=E['meta'];held=np.isin(m['subject'],m['subject'][m['primary']])&(m['register']<2)
    require(not set(P['meta']['family'][sel])&set(m['family'][held]),'family')
    table=[];cases=[];family=[]
    for arm in ['H','H28','H30','Z','N9998','H_self','H_N','rollH']:
        h=ARMS.index(arm)
        v=(P['L'][sel,h]-P['L'][sel,0]).mean(0);v-=v.mean()
        cases.append(dict(arm=arm,shift=v.tolist()))
        for register in [0,1]:
            for order in [0,1]:
                test=held&(m['register']==register)&(m['order']==order)
                F=E['L'][test,0];diff=E['L'][test,h]-F;diff-=diff.mean(1,keepdims=True)
                y=F+v;pred=np.where((y==y.max(1,keepdims=True)).sum(1)==1,y.argmax(1),-1)
                b=E['win'][test,0];a=E['win'][test,h];gold=m['gold'][test];flip=a!=b
                fac=m['family'][test];f,idx,n=np.unique(fac,return_inverse=True,return_counts=True)
                weights=np.random.default_rng(4540).multinomial(len(f),np.ones(len(f))/len(f),size=4000)
                def total(x):return np.bincount(idx,weights=x)
                den=total((diff*diff).sum(1));err=total(((diff-v)**2).sum(1))
                rr=1-(weights@err)/(weights@den)
                lo,hi=np.quantile(rr,[.025,.975])
                paired=boot((a==gold).astype(float)-(pred==gold),fac)[0]
                table.append(dict(arm=arm,register=register,order=order,n=int(test.sum()),correctBase=int((b==gold).sum()),
                  actual=int((a==gold).sum()),predicted=int((pred==gold).sum()),actualWhite=int((a==9).sum()),predWhite=int((pred==9).sum()),
                  flips=int(flip.sum()),correctChanges=int((flip&(pred==a)).sum()),falseChanges=int((~flip&(pred!=b)).sum()),
                  accuracyGap=paired[0],gapLo=paired[1],gapHi=paired[2],R=1-err.sum()/den.sum(),lo=lo,hi=hi))
        if arm in ['H','N9998']:
            for key,X,use in [('pilot',P,sel),('eval',E,m['primary'])]:
                label=X['meta']['gold']
                for k in np.unique(label[use]):
                    t=use&(label==k)
                    family.append(dict(arm=arm,sheet=key,color=int(k),n=int(t.sum()),base=int(X['ok'][t,0].sum()),
                        actual=int(X['ok'][t,h].sum()),whiteBefore=int((X['win'][t,0]==9).sum()),whiteAfter=int((X['win'][t,h]==9).sum())))
    note=dict(provenance=E['p']['provenance'],source=[sha(Y['d']/'index.json')for Y in [P,E]],code=sha(Path(__file__)),means=cases)
    if write:save(BR/'shifts.json',note)
    else:require(note==read(BR/'shifts.json'),'means')
    for name,v in [('contrasts',table),('colors',family)]:
        path=BR/(name+'.csv')
        if write:tables(path,v)
        else:
            with path.open(encoding='utf-8-sig',newline='')as fp:require(list(csv.DictReader(fp))==[{k:str(t)for k,t in a.items()}for a in v],'table')
    print(now(),write,table[0],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):mean40(sys.argv[1]=='local')
