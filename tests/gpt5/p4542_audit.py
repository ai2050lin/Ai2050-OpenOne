"""P4542 local integrity audit with independent numerical recomputations using raw scores. No CUDA."""
from p4542_input import *
STAGES=['discover','rank','causal','transfer','effects','direction','preference','input','paths','blocks','isolate','chain','endpoint']
def rows(tag,file):
    with (D/tag/'local'/(file+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def audit():
    print(now(),'versions',flush=True)
    prev();ix={};runtime={};code={p.name:sha(p)for p in sorted(HERE.glob('p4542_*.py'))}
    for k in STAGES:
        ix[k]=verify(k);plan=read(D/k/'offline_plan.json');loc=D/k/'local'
        require(plan['snapshot']==read(hist.R/'eval/offline_plan.json')['snapshot']and all(ix[tag]==v for tag,v in plan['dependencies'].items()),k)
        if (loc/'runtime.json').exists():
            rt=read(loc/'runtime.json');lines=(loc/'output.log').read_text(encoding='utf8').splitlines()
            require(rt['offline']and rt['receipt']is None and rt['plan']==sha(D/k/'offline_plan.json') and 'done ' in lines[-1],'gpu')
            runtime[k]=[lines[0],lines[-1]]
    require(set(runtime)=={'causal','discover','input','blocks','chain'},'GPU')
    old_digest=sha(D/'audit.json');record=read(D/'audit.json')
    require(old_digest=='814460764d243f762673d32cc2b2db79da9f7eee66e1c1149248fcd2f6f06abc' and
            all(ix[k]==v for k,v in record['success'].items())and len(record['success'])==11,'initial audit')
    require(all(k=='p4542_audit.py'or code[k]==v for k,v in record['code'].items()),'original scripts')
    cfg=read(D/'rank/local/fixed.json')
    require(cfg==read(D/'causal/offline_plan.json')['selection']and sum(len(v['candidate'])for v in cfg['selection'].values())==16,'candidates')
    reg=rows('rank','ranking');require(len(reg)==320,'rank')
    X,raw,idx,u,j,ids,end,changed,same,tokens=layout42();m=X['meta']
    a=D/'causal/local';b=D/'input/local';v=np.load(a/'causal.npz');h=np.load(b/'input.npz')
    root=D/'chain/local';chain=np.load(root/'chain.npz')
    for key in ['hs12','h40']:
        require(np.array_equal(np.load(root/(key+'.npy'),mmap_mode='r')[:,:2],
                               np.load(a/(key+'.npy'),mmap_mode='r')[:,:2]),key)
    for k in ['native','V28','V30']:
        require(np.array_equal(chain[k][:,:2],v[k][:,:2]),'replay '+k)
    require(np.array_equal(chain['raw'],v['raw']) and np.array_equal(chain['ix'],v['ix']),'causal alignment')
    from p4542_chain import MODES as RECOVERY
    endpoint=rows('endpoint','paths')
    old=np.load(DIR/'windows/local/window.npz')
    for k in ['raw','ix']:require(np.array_equal(old[k],v[k])and np.array_equal(h[k],v[k]),k)
    for k in ['native','V28','V30']:
        require(np.array_equal(v[k][:,:2],old[k][:,[0,6]])and np.array_equal(h[k][:,:2],v[k][:,:2]),k)
    for k in ['h40','hs12']:
        x=np.load(a/(k+'.npy'),mmap_mode='r')[:,:2]
        require(np.array_equal(x,np.load(b/(k+'.npy'),mmap_mode='r')[:,:2]),k)
        if k=='h40':require(np.array_equal(x,np.load(DIR/'windows/local/h40.npy',mmap_mode='r')[:,[0,6]]),k)
    print(now(),'independent calculation',flush=True)
    tags=rows('effects','effects')+rows('paths','paths')
    directional=rows('direction','direction');rr={};y=m['gold'][idx]
    block=np.load(D/'blocks/local/blocks.npz')['metrics'].astype(float)
    require(np.allclose(block[:,:,0,:2,0,0],h['traces'][:5,:,:,0,0],atol=1e-6,rtol=3e-5),'blocks')
    require(np.array_equal(block[1,:,:,:,3],block[1,:,:,:,1])==False,'intervene MLP')
    sub=rows('isolate','blocks');design=read(D/'blocks/offline_plan.json')['design']
    for o in [0,1]:
        r=np.flatnonzero((raw<8*413)&(raw%8>=4)&((raw%4)//2==o)&(np.arange(len(raw))<2996))
        require(len(r)==764 and np.array_equal(r[::2]^1,r[1::2]),'setup')
        gen,inv,c=np.unique(m['genus'][idx[r]],return_inverse=True,return_counts=True)
        w=1/c[inv];require(len(gen)==44 and len(set(m['family'][idx[r]]))==23,'groups')
        for i,label in enumerate(['raw','unit']):
            ev=block[4,r,i,0]
            for j,arm in enumerate(design['names']):
                pred=w@(2*ev[:,j,2]-ev[:,j,1])/(w@ev[:,0,0])
                row=next(q for q in sub if q['pool']=='primary'and q['reg']=='1'and q['order']==str(o)and q['site']=='diff'and q['scale']==label and q['hs']=='4'and q['arm']==arm)
                require(abs(pred-float(row['R']))<1e-5,'energy '+arm)
        for mode in ('native','read'):
            for z,names,label in [(v,ARMS,'causal'),(h,MODES,'input'),(chain,RECOVERY,'chain')]:
                L=z[mode][r,:,:11].astype(float)
                energy=lambda x:float(w@np.var(x,axis=-1))
                for k,tag in enumerate(names[2:],2):
                    R=1-energy(L[:,1]-L[:,k])/energy(L[:,1]-L[:,0])
                    result=[float(q['R'])for q in (endpoint if label=='chain' else tags) if q['arm']==tag and q['mode']==mode and q['reg']=='1'and q['order']==str(o)and q['pool']=='primary']
                    require(len(result)==1 and abs(result[0]-R)<1.e-10,tag)
                    rr['.'.join([mode,str(o),tag])]=R
            L=v[mode][...,:11].astype(float)
            def margin(r):
                own=L[r,1,y[r]]-L[r,0,y[r]]
                alt=L[r,1,y[r^1]]-L[r,0,y[r^1]]
                return alt-own
            row=next(q for q in directional if q['arm']=='W'and q['mode']==mode and q['reg']=='1'and q['order']==str(o))
            require(abs(w@margin(r)/w.sum()-float(row['margin']))<1.e-10 and (np.minimum(margin(r),margin(r^2)).reshape(-1,2)>0).all(1).sum()==int(row['twoOrders']),'orientation')
    q=np.load(D/'transfer/local/prediction.npz')
    require(q['disjoint'].all()and np.array_equal(q['index'],grids(X)[0]),'transfer')
    tr=rows('transfer','transfer')
    for i in [0,1]:
        for o in [0,1]:
            ab=grids(X)[1]['primary'][:,:,i,o]
            _,inv,c=np.unique(m['genus'][ab[:,0]],return_inverse=True,return_counts=True)
            yhat=q[str(i)+'crossh12'][:,:11]
            diff=yhat
            lut={k:u for u,k in enumerate(q['index'][:,i,o])}
            y0=X['Y'][ab[:,0]]-X['Y'][ab[:,1]]
            pred=np.stack([diff[lut[x]]-diff[lut[y]]for x,y in ab])
            R=1-(sq(y0-pred)/c[inv]).sum()/(sq(y0)/c[inv]).sum()
            row=next(z for z in tr if z['target']=='Y'and z['reg']==str(i)and z['order']==str(o)and z['mask']=='all'and z['pool']=='primary'and z['source']=='cross'and z['predictor']=='h12')
            require(abs(R-float(row['R']))<1.e-10,'transfer R')
    out=dict(phase=4542,parent=PREV,offline=True,receipt=None,success=ix,runtime=runtime,code=code,independent_R=rr,
         limits='Local recomputation on exposed material. No new blind samples, unconditioned text scoring, true fact editing or replication.')
    out['initial_audit']=old_digest
    require(all(rr[k]==v for k,v in record['independent_R'].items()),'original numerical check')
    path=D/'final.json'
    if path.exists():require(read(path)==out,'audit drift')
    else:save(path,out)
    items=[v for v in D.rglob('*')if v.is_file()]
    print(now(),sha(path),len(items),sum(p.stat().st_size for p in items),len(rr),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit()
