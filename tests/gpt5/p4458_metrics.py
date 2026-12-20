"""Cross-wording measurements; never present first-field joint decoding as a legitimate task."""
from p4458_run import np,TRAIN,T,INDICES,PILOT,need,fit,f64,read,new,end

def hit(x,t):
    top=x.max(1,keepdims=True)
    return ((x==top).sum(1)==1)&(x.argmax(1)==t)

def aggregate(pred,t):
    s=pred.reshape(-1,80,2)
    return dict(name=hit(s.sum(2),t//2),role=hit(s.sum(1),t%2),
                joint=hit(pred,t),absolute=hit(abs(pred),t))

def outputs(x):
    gram=x@x[:640].T
    preds=[]
    for tr in TRAIN:
        xx=gram[tr][:,tr]
        xx.flat[::321]+=fit.REG*xx.diagonal().mean()
        y=(T[tr,None]==np.arange(160)).astype(float)
        preds.append(gram[:,tr]@np.linalg.solve(xx,y))
    return np.stack(preds)

def expanded(k):
    return np.r_[1600:1792,PILOT[k],2080:2336]

def paired(v,pairs):
    return v[pairs].all(1)

def amps(pred,k,pairs):
    ix=INDICES[k]
    old=pred[:,:640]
    m0=np.where(T[None,:640,None]==np.arange(160),old,np.inf).min(1)
    h0=np.where(T[None,:640,None]==np.arange(160),0.,abs(old)).max(1)
    here=pred[:,ix]
    positive=T[ix,None]==np.arange(160)
    m1=np.where(positive,here,np.inf).min(1)
    h1=np.where(positive,0,abs(here)).max(1)
    full=abs(pred[:,expanded(k)]).max(1)
    m=np.minimum(m0,m1)
    h=np.maximum(h0,h1)
    ok=(m>0)&(h<=m*.1)
    extended=ok&(full<=.1*m)
    a=paired(ok.all(0),pairs)
    b=paired(extended.all(0),pairs)
    result=dict(within=int(a.sum()),extra=int(b.sum()),within_targets=int(ok.all(0).sum()),
        extra_targets=int(extended.all(0).sum()),min_old=float(np.median(m0)),min_new=float(np.median(m1)),
        max_old=float(np.median(h0)),max_new=float(np.median(h1)),max_extra=float(np.median(full)))
    return result,a,b,m,h,full

def diagnose(pred,k,pairs,records,labels):
    summ,before,after,m,h,ex=amps(pred,k,pairs)
    ix=INDICES[k]
    ext=expanded(k)
    classifications={
       'old_pilot_white':(ext<1792)&(labels[ext]=='white'),
       'old_pilot_other':(ext<1792)&(labels[ext]!='white'),
       'new_pilot_white':(ext>=1792)&(ext<2080)&(labels[ext]=='white'),
       'new_pilot_other':(ext>=1792)&(ext<2080)&(labels[ext]!='white'),
       'bird_white':(ext>=2080)&(labels[ext]=='white'),
       'bird_other':(ext>=2080)&(labels[ext]!='white')}
    need((sum(x.astype(int) for x in classifications.values())==1).all(),'partition')
    changed=before&~after
    detail=[]
    failures={}
    for tag,mask in classifications.items():
        vals=pred[:,ext[mask],:].max(1,initial=0)
        failures[tag]=~paired((vals<=.1*m).all(0),pairs)
    counts=np.stack(list(failures.values())).sum(0)
    need(np.array_equal((counts>0)&before,changed),'union')
    harm=[]
    for p,(j,l) in enumerate(pairs):
        subset=[j,l]
        data=pred[:,ext][:,:,subset]
        ix1,ix2,ix3=np.unravel_index((data/np.maximum(m[:,None,subset],1.e-60)).argmax(),data.shape)
        r=ext[ix2]
        harm.append(dict(cell=k,A=records[j//2*8]['noun'],B=records[l//2*8]['noun'],part=int(j%2),
             before=bool(before[p]),after=bool(after[p]),lost=bool(changed[p]),
             reasons='|'.join(tag for tag,flags in failures.items() if flags[p]) if changed[p] else '',
             worst=records[r]['case_id'],object=records[r]['noun'],answer=labels[r],
             worst_ratio=float(data[ix1,ix2,ix3]/max(1.e-60,m[ix1,subset[ix3]]))))
    for f,arr in enumerate(pred):
        for j in range(160):
            a=T[ix]==j
            other=T[ix]==(j^1)
            white=(labels[ix]=='white')&~(a|other)
            remaining=~(white|a|other)
            z=arr[ix,j]
            b0=arr[:640,j]
            good=T[:640]==j
            worst=ix[np.argmax(np.where(a,-1,z))]
            added=ext[arr[ext,j].argmax()]
            detail.append(dict(cell=k,fit=f,target=j,noun=records[j//2*8]['noun'],part=j%2,
                  min_old=float(b0[good].min()),min_new=float(z[a].min()),h_old=float(b0[~good].max()),
                  h_opposite=float(z[other].max()),h_white=float(z[white].max(initial=0)),
                  h_other=float(z[remaining].max(initial=0)),worst_new=records[worst]['case_id'],
                  new_group='same_other_part' if T[worst]==j^1 else 'other_white' if labels[worst]=='white' else 'remaining',
                  h_extra=float(ex[f,j]),worst_extra=records[added]['case_id'],worst_noun=records[added]['noun'],
                  worst_color=labels[added],fail_opposite=bool(z[other].max()>.1*m[f,j]),
                  fail_other_white=bool(z[white].max(initial=0)>.1*m[f,j]),
                  fail_remaining=bool(z[remaining].max(initial=0)>.1*m[f,j]),
                  fail_shrink=bool(b0[~good].max()>.1*m[f,j] and b0[~good].max()<=.1*b0[good].min())))
    group=dict(total=int(changed.sum()),unique_names=len({r[c] for r in harm if r['lost'] for c in ['A','B']}),
      any={k:int((changed&v).sum()) for k,v in failures.items()},
      uniquely_recovered={k:int((changed&v&(counts==1)).sum()) for k,v in failures.items()})
    summ.update(loss=group,failures={key:sum(d[key] for d in detail) for key in
             ['fail_opposite','fail_other_white','fail_remaining','fail_shrink']})
    return summ,detail,harm

def decode(pred,key,pos,pairs):
    ans=[]
    for label in ['old','A','B','S']:
        sides=[]
        for f,values in enumerate(pred):
            idx=TRAIN[1-f] if label=='old' else INDICES[label]
            sides.append(aggregate(values[idx],T[idx]))
        metrics={}
        for order,select in [('both',np.ones(320,bool)),('NP',np.arange(320)%4<2),('PN',np.arange(320)%4>=2)]:
            for tag in sides[0]:
                valid=pos!=0 or (order,tag) in [('NP','name'),('PN','role')]
                for f in (0,1):metrics[order+'_'+tag+str(f)]=float(sides[f][tag][select].mean()) if valid else None
                metrics[order+'_'+tag]=min(metrics[order+'_'+tag+str(f)] for f in (0,1)) if valid else None
        row=dict(field=key,pos=pos,cell=label,**metrics)
        if label=='old' or pos==0:
            vals={a:None for a in ['within','extra','within_targets','extra_targets','min_old','min_new','max_old','max_new','max_extra']}
            lin=dict(within=None,extra=None)
        else:
            vals=amps(pred**2,label,pairs)[0]
            lin=amps(pred,label,pairs)[0]
        ans.append(dict(row,**vals,linear=lin['within'],linear_extra=lin['extra']))
    return ans

def first3(mask):
    return next((j for j in range(len(mask)-2) if all(mask[j:j+3])),None)

def analyse_layers(table):
    idx={(r['field'],r['pos'],r['cell']):r for r in table}
    out={}
    for pos in [1,2,3]:
        report={}
        for order in ['both','NP','PN']:
            for which in ('name','role','joint','absolute'):
                key=order+'_'+which
                cells={label:[idx[(str(j),pos,label)][key] for j in range(41)] for label in ['old','A','B','S']}
                first={label:first3([x>=.9 for x in rates]) for label,rates in cells.items()}
                first['divergence']=first3([min(a,b)>=.8 and b-c>=.2-1e-12 for a,b,c in zip(cells['old'],cells['A'],cells['B'])])
                report[key]=first
        out[str(pos)]=report
    return out

def analyze(raw,records,pairs,labels,log):
    table=[]
    details=[]
    losses=[]
    rep={}
    old=read(end.D/'conclusion.json')['cells']
    for j in (33,34):
        x=f64(raw(f'natural_b{j}.npz'))
        preds=outputs(x)
        del x
        if j==33:
            expected=old
            with np.load(new.D/'outputs.npz') as v:
                for f in (0,1):
                    need(np.allclose(preds[f,np.r_[0:1280,1600:1984,2080:2336]],v['b33_product_'+str(f)],atol=1e-7,rtol=1e-7),'frozen output')
            for key,name in zip(['A','B','S'],['A_long','B_long','B_short']):
                summary,d,h=diagnose(preds**2,key,pairs,records,labels)
                target=expected[name]['methods']['square']
                need(summary['within']==target['within']['joint'] and summary['extra']==target['expanded']['joint'],'old decisions')
                rep[key]=summary
                details.extend(d)
                losses.extend(h)
        table.extend(decode(preds,'b'+str(j)+'_product',3,pairs))
        log(j-32,43)
    for start in range(0,41,8):
        block=raw(f'states_{start:02d}.npz')
        for i,layer in enumerate(block):
            for pos in range(4):
                pred=outputs(f64(layer[:,pos]))
                table.extend(decode(pred,str(start+i),pos,pairs))
            if (start+i)%4==0:log(start+i+3,43)
        del block
    need(len(table)==664 and len(details)==960 and len(losses)==171,'result coverage')
    rep['layers']=analyse_layers(table)
    return table,details,losses,rep
