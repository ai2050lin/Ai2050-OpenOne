"""Pointwise and end-to-end tests of pre-name frame plus self."""
from p4543_effects import measure,cohorts
from p4543_frame import *
ARMS=NAMES
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta'];root=D/sys.argv[1]/'local'
    z=np.load(root/'intervene.npz');nat=z['native'];a0=np.arange(len(ids));gold=m['gold'][ix]
    require(np.array_equal(ix,z['ix'])and np.array_equal(raw,z['raw']),'roster')
    LL={k:center(z[k][...,:11].astype(float))for k in ['native','read']}
    measures={k:measure(v)for k,v in LL.items()}
    for l in HEAD:measures['V'+str(l)]=measure(unpack(z['V'+str(l)]))
    h=np.load(root/'hs12.npy',mmap_mode='r')
    measures['hs12']=np.concatenate([measure(unpack(x)) for x in np.array_split(h,75)])
    t=z['traces'].astype(float)
    for l in [1,4,8,11]:
        measures['diff'+str(l)]=t[l-1,:,0]
        measures['all'+str(l)]=t[l-1].sum(1)
    rows=[];checks=[];vs=[];pairs=[];examples=[]
    for record,ab,agg in cohorts(m,ix,raw):
        for mode,v in measures.items():
            err,eng,proj=v[ab].mean(1).transpose(2,1,0);e=err[0];base=dict(**record,mode=mode)
            for a,k in enumerate(ARMS):
                row=dict(**base,arm=k)
                ratios(row,agg,R=(e-err[a],e),vsP=(err[2]-err[a],err[2]),signed=(proj[a],e),energy=(eng[a],e))
                rows.append(row)
            for a,c in [(7,4),(5,4),(6,4),(8,7),(9,7),(10,7),(13,7),(7,14),(7,15),(12,2)]:
                row=dict(**base,first=ARMS[a],control=ARMS[c]);ratios(row,agg,gain=(err[c]-err[a],e))
                vs.append(row)
        for mode,L in LL.items():
            actions=win(L);choices=actions[ab];right=gold[ab];start=choices[:,:,0];target=choices[:,:,1]
            correct=start==right;sel=target!=start;both=correct.all(1)
            for a,k in enumerate(ARMS):
                new=choices[:,:,a];lost=correct&(start!=new)
                row=dict(**record,mode=mode,arm=k,right=int(correct.sum()),lost=int(lost.sum()),targetChanges=int(sel.sum()),
                    matched=int((sel&(new==target)).sum()),extra=int((~sel&(new!=start)).sum()),ties=int((new<0).sum()),
                    both=int(both.sum()),lostPairs=int((both&lost.any(1)).sum()),flips=int((start!=new).sum()))
                if record['pool']=='primary':
                    y=L[:,a]-L[:,0];inc=(y[a0,gold[a0^1]]-y[a0,gold])[ab]
                    ratios(row,agg,margin=(inc.mean(1),np.ones(len(ab))))
                    row['bothToward']=int((inc>0).all(1).sum())
                else:row.update(margin='',marginLo='',marginHi='',bothToward='')
                checks.append(row)
            if mode=='native':
                for b,(s,t0)in enumerate(ab):
                    pairs.append(dict(**record,idA=ids[s],idB=ids[t0],A=right[b,0],B=right[b,1],changed=int(diff[s].sum()),
                         **{k+str(x):choices[b,x,a] for a,k in enumerate(ARMS) for x in [0,1]}))
    for n in np.flatnonzero((ids==1010)&(ids[a0^1]==4458)):
        for s in [n,n^1,n^2,n^3]:
            for i,k in enumerate(ARMS):
                y=nat[s,i]
                examples.append(dict(qid=ids[s],name=m['name'][ix[s]],gold=gold[s],arm=k,choice=win(y[:11]),
                    margin=float(y[9]-y[4]),read=float(LL['read'][s,i,9]-LL['read'][s,i,4])))
    require(len(pairs)==1498 and len(examples)==len(ARMS)*4,'coverage')
    for name,z in [('effects',rows),('vs',vs),('answers',checks),('pairs',pairs),('example',examples)]:
        check41(d,name+'.csv',z,store)
    print({v['arm']:round(v['R'],3)for v in rows if v['reg']==1 and v['mode']=='native'and v['order']==0 and v['pool']=='primary'})
    src=np.load(root/'units.npz');orig=np.load(D/'replay/local/units.npz')
    row=src['row'];pos=src['pos'];oracle=orig['oracle']
    require(np.array_equal(row,orig['row']) and np.array_equal(pos,orig['pos']),'aligned')
    real=diff[row,pos];first=pos==diff.argmax(1)[row]
    val=src['quality'].astype(float)
    out=[];illustrate=[]
    for a,(lab,arr) in enumerate([('pred256',orig['picked']),('frame256',src['frame']),('frameOwn',src['prior'])]):
        hits=np.zeros(len(row))
        for s in np.array_split(np.arange(len(row)),64):
            lookup=np.zeros((len(s),17408),bool)
            lookup[np.arange(len(s))[:,None],oracle[s]]=True
            hits[s]=lookup[np.arange(len(s))[:,None],arr[s]].mean(1)
        for site,flag in [('first',first),('changed',real),('subsequent',real&~first),('all',np.ones(len(row),bool))]:
            by=np.zeros((3000,8))
            np.add.at(by,row[flag],np.column_stack([val[flag,a],hits[flag],np.ones(sum(flag))]))
            for record,ab,agg in cohorts(m,ix,raw):
                if record['reg']==0 and site!='changed':continue
                e,full,C,B,power,ceiling,overlap,n=by[ab].mean(1).T
                if not(agg([e,n])>0).all():continue
                q=dict(**record,method=lab,site=site)
                ratios(q,agg,miss=(e-C,e),wrongValue=(B,e),R=(C-B,e),fullR=(e-full,e),overlap=(overlap,n),oracle=(ceiling,e),retained=(C,e))
                out.append(q)
        for k in np.flatnonzero((ids[row]==1010)&(ids[row^1]==4458)&real):
            illustrate.append(dict(method=lab,pos=pos[k],overlap=round(hits[k]*256),units=' '.join(map(str,arr[k,:12]))))
    check41(d,'error.csv',out,store);check41(d,'positions.csv',illustrate,store)
if __name__=='__main__':
    calc(protocol('scored',dict(**SPEC,failed='9dbe6478d4ce422d829edd3004650daab0e41f968d9b533d99152e43749b821e',fix='Check 4 examples x actual count of 16 conditions, original 96 was for replay only.',error='For changed tokens sum squared error of true activation differences on omitted units and magnitude error on selected units. Pre-down only. Compare to final scores separately. Same token topk ties not evidence of selection.'),['effects','estimate','scored','frame','intervene','replay'],[sys.argv[1]]),run)
