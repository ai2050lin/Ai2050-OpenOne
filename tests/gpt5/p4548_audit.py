"""Independent reduction of the saved local spectra, native gate and intervention signals."""
from p4548_base import *
def table48(tag,f):
    with (D/tag/'local'/(f+'.csv')).open(encoding='utf-8-sig',newline='')as h:return list(csv.DictReader(h))
def audit():
    prev()
    stages=['basis','geometry','joint','gate','scores']
    ix={k:verify(k)for k in stages}
    for k in stages:
        p=read(D/k/'offline_plan.json')
        require(p['phase']==4548 and p['receipt'] is None and p['design']['arms']==ARMS48 and all(ix[n]==v for n,v in p['dependencies'].items()),'stage')
    x,raw,ids,_,_,qid,end,diff,same,tok=layout42()
    m=x['meta']
    basis=np.load(D/'basis/local/basis.npz');net=np.load(D/'joint/local/intervene.npz');gate=np.load(D/'joint/local/units.npz')
    rows,cols=gate['row'],gate['pos']
    require(np.array_equal(net['ix'],ids) and np.array_equal(net['raw'],raw) and np.array_equal([rows,cols],np.where(diff|same)),'IDs')
    require(np.array_equal(basis['rows'],rows) and np.array_equal(basis['positions'],cols),'alignment')
    for a in [basis,net,gate]:
        for k in a.files:require(np.isfinite(a[k]).all(),k)
    code={f.name:sha(f)for f in sorted(HERE.glob('p4548_*.py'))}
    s=basis['S'];right=basis['B'].astype(float)
    require(np.allclose(right.T@right,np.eye(len(s)),atol=3.e-7),'right directions')
    require(np.allclose(s,np.load(SRC43/'formula/local/map.npz')['singular'],atol=1.e-12,rtol=0),'spectrum')
    plate=table48('scores','scores');damage=table48('scores','harm')
    checks=dict(recovery=0,loss=0,geometry=0,gates=0)
    def sameval(k,v,y):require(abs(float(v[k])-y)<1.e-8,k+' mismatch')
    b=basis['stats'];g=gate['metrics']
    idx=np.arange(2996)
    kref=table48('geometry','geometry');sref=table48('gate','gates')
    methods=ALTS+['both484','context484','contextFull','contextWrongK']
    for reg in [0,1]:
        for order in [0,1]:
            for pool,valid in [('primary',raw[idx]<413*8),('same',raw[idx]>=413*8)]:
                use=idx[valid&(m['register'][ids[idx]]==reg)&(m['order'][ids[idx]]==order)]
                gen=m['genus'][ids[use]]
                _,j,n=np.unique(gen,return_inverse=True,return_counts=True);w=1./n[j]
                def subset(rec):return rec['pool']==pool and int(rec['reg'])==reg and int(rec['order'])==order
                for mode in ['native','read']:
                    y=net[mode][use,:,:11].astype(float)
                    err=(np.var(y-y[:,1:2],axis=-1)*w[:,None]).sum(0)
                    for rec in plate:
                        if not subset(rec)or rec['mode']!=mode:continue
                        i=ARMS48.index(rec['arm'])
                        for key,ref in [('R',0),('overP',2)]:sameval(key,rec,1-err[i]/err[ref]);checks['recovery']+=1
                    c=y.argmax(2);c[(y==y.max(2,keepdims=True)).sum(2)>1]=-1
                    good=c[:,0]==m['gold'][ids[use]]
                    for rec in damage:
                        if not subset(rec)or rec['mode']!=mode:continue
                        lose=good&(c[:,ARMS48.index(rec['arm'])]!=c[:,0])
                        sameval('lost',rec,lose.sum());sameval('pairLoss',rec,(good.reshape(-1,2).all(1)&lose.reshape(-1,2).any(1)).sum());checks['loss']+=2
                for area in ['changed','first','later','hard','sameAfter','unseenBoth']:
                    if area=='unseenBoth':
                        _,dev,_,tokens=descriptors(split()[0].ravel());novel=~np.isin(tok[rows,cols],tokens[dev])&~np.isin(tok[rows^1,cols],tokens[dev])
                    first=diff.argmax(1)[rows];flag=diff[rows,cols]
                    take=np.isin(rows,use)
                    if area=='changed':take&=flag
                    if area=='first':take&=cols==first
                    if area in ('later','hard'):take&=flag&(cols>first)
                    if area=='hard':take&=(cols>=end[rows]-(diff|same)[rows].sum(1)+2)
                    if area=='sameAfter':take&=(~flag)&(cols>first)
                    if area=='unseenBoth':take&=flag&novel
                    if not take.any():continue
                    sel=rows[take]
                    _,j,n=np.unique(m['genus'][ids[np.unique(sel)]],return_inverse=True,return_counts=True)
                    wt=(1./n[j])[np.unique(sel,return_inverse=True)[1]]
                    geom=np.einsum('i,ijk->jk',wt,b[take])
                    actual=np.einsum('i,ijk->jk',wt,g[take].astype(float))
                    for v in kref:
                        if not subset(v)or v['area']!=area:continue
                        x0,x1,y0,y1=geom[ALTS.index(v['arm'])]
                        sameval('retention',v,1-y1/y0);checks['geometry']+=1
                    for v in sref:
                        if not subset(v)or v['area']!=area:continue
                        e,l,z,a,_,hit,_,_=actual[methods.index(v['arm'])]
                        sameval('hit',v,hit/wt.sum()/256);sameval('sparse',v,(z-a)/e);sameval('dense',v,1-l/e);checks['gates']+=3
    require(checks['recovery']==1536//2 and checks['loss']==768 and checks['geometry']==len(kref) and checks['gates']==3*len(sref),'total')
    lines=(D/'joint/local/output.log').read_text(encoding='utf8').splitlines()
    def maximum(k):return max(float(s.split(k+'=')[1].split()[0]) for s in lines if k+'=' in s)
    require('done 41/41' in lines[-1],'done')
    result=dict(code=code,success=ix,prior=PREV,phase=4548,offline=True,archived=False,independent_node=False,checks=checks,
        gpu=dict(seconds=maximum('elapsed_s'),peak=maximum('peak_MiB'),shared=maximum('shared_MiB'),first=lines[0].split()[0],last=lines[-1].split()[0]))
    dest=D/'final.json'
    if dest.exists():require(read(dest)==result,'drift')
    else:save(dest,result)
    print(result['gpu'],checks,sha(dest),flush=True)
if __name__=='__main__':audit()
