"""Readouts for the equal terminal token experiment. No model fitting."""
from p4541_early import *
def run(d,write):
    X=fields('eval');m=X['meta'];raw,ix,u,j,end=roster(X)
    z=np.load(DIR/sys.argv[1]/'local/partial.npz')
    other=np.load(DIR/'source/local/patch.npz');ref=other['scores'][raw]
    require(np.array_equal(ix,z['ix'])and np.array_equal(raw,z['raw']),'ids')
    require(np.array_equal(z['native'][:,[0,1,7]],ref[:,[0,0,7]]),'output replay')
    dose=z['dose'].astype(float);err=np.abs(dose[:,1]-dose[:,0])
    matched=(dose[:,0]>1e-6)&(err<=dose[:,0]*.05)
    items=[];checks=[];examples=[];leaves=[]
    names=m['qid'][ix];g=m['gold'][ix];target=np.arange(len(raw))^1
    H=raw//8;valid=np.arange(len(raw))<2996
    U={l:unpack(z['V'+str(l)]) for l in HEAD}
    for l in HEAD:
        vals=other['qkv'+str(l)][raw,end+65]
        require(np.array_equal(vals,z['V'+str(l)][:,0])and np.array_equal(vals[target],z['V'+str(l)][:,7]),'natural V donor')
    for r in [0,1]:
        for o in [0,1]:
            for pool,key in [('primary',H<413),('same',H>=413)]:
                ab=np.flatnonzero(valid&key&(m['register'][ix]==r)&(m['order'][ix]==o)).reshape(-1,2)
                a,b=ab.T;require(np.array_equal(a^1,b),'both recipients')
                f=m['family'][ix[a]];ge=m['genus'][ix[a]];agg=group(f,ge)
                base=dict(reg=r,order=o,pool=pool,n=len(a),genera=len(set(ge)),families=len(set(f)),matched=int(matched[ab].all(1).sum()))
                for mode in ['V28','V30','native','read']:
                    color=mode in ('native','read')
                    val=center(z[mode][...,:11].astype(float)) if color else U[int(mode[1:])]
                    delta=val[ab]-val[ab,:1]
                    T=delta[:,:,7];e=sq(T).mean(1);control=sq(delta[:,:,6]-T).mean(1)
                    for k in range(1,7):
                        Y=delta[:,:,k];row={**base,'mode':mode,'arm':ARMS42[k]}
                        loss=sq(Y-T).mean(1)
                        ratios(row,agg,R=(e-loss,e),benefit=(control-loss,e),signed=(dot(Y,T).mean(1),e),energy=(sq(Y).mean(1),e))
                        items.append(row)
                    if not color:continue
                    A=win(val);start=(A[ab,0]==g[ab]).all(1);baseline=A[ab,0];final=A[ab,7]
                    for k,tag in enumerate(ARMS42):
                        changed=baseline!=final;sel=A[ab,k]
                        checks.append(dict(**base,mode=mode,arm=tag,changes=int(changed.sum()),recovered=int((changed&(sel==final)).sum()),
                            excess=int((~changed&(sel!=baseline)).sum()),correctStart=int(start.sum()),lostAny=int(sum(start&~(sel==g[ab]).all(1))),
                            reverse=int(sum(start&(sel==g[ab[:,::-1]]).all(1)))if pool=='primary'else ''))
                    if mode=='native':
                        for a1,b1 in zip(a,b):
                            leaves.append(dict(**base,A=names[a1],B=names[b1],pairMatched=bool(matched[a1] and matched[b1]),
                               **{tag+str(s):A[n,k]for s,n in enumerate([a1,b1])for k,tag in enumerate(ARMS42)}))
    # Frozen, clearly post hoc counterexample from source, not selected on earlier interventions.
    for ai in np.flatnonzero((names==1010)&(names[target]==4458)):
        for n in [ai,ai^1,ai^2,ai^3]:
            for series,vs,labels,arms in [('earlier',z['native'],ARMS42,range(8)),('path',ref,ARMS41,[0,1,2,3,4,5,7,8,11,12])]:
                for k in arms:
                    e=vs[n,k];examples.append(dict(id=names[n],name=m['name'][ix[n]],order=m['order'][ix[n]],series=series,arm=labels[k],white=float(e[9]),green=float(e[4]),
                       margin=float(e[9]-e[4]),top=win(e[:11]),actual=int(e[11])if e[13]>e[14]else -1))
    require(len(examples)==72,'fixed pair')
    for key,rows in [('effects',items),('decisions',checks),('named',examples),('pairs',leaves)]:check41(d,key+'.csv',rows,write)
    print('dose',matched[:-4].sum(),err.max(),[(v['mode'],v['arm'],round(v['R'],4))for v in items if v['reg']==1 and v['order']==0 and v['pool']=='primary'])
if __name__=='__main__':
    p=plan(dict(scope='Early equal-end V and output recovery vs pin. Fixed example IDs 1010/4458, already seen. No early-stage result used to select example.'),['bridge','source','route','early','impact'],[sys.argv[1]])
    cpu(sys.argv[2],p,run)
