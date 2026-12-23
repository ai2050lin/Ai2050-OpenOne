"""P4575 Independent remeasurement of full and masked trajectories and signed response."""
from p4575_positions import *
from tokenizers import Tokenizer
AT=ROOT75/'atlas'
def check75(tag):
    d=ROOT75/tag/'local';idx=jsonread(d/'index.json')
    need(idx['state']=='completed',tag)
    check(d.parent/'offline_plan.json',idx['plan'])
    p=jsonread(d.parent/'offline_plan.json')
    need(p['parent']==BASE74 and p['design']['arms']==NAMES and p['offline'] and not p['receipt'],'offline')
    for f,h in p['code'].items():check(Path(__file__).with_name(f),h)
    for f,h in idx['files'].items():check(d/f,h)
    a=np.load(d/'site.npz')
    need(np.array_equal(a['matched'],matched) and np.array_equal(a['donors'],donors) and np.array_equal(a['lengths'],lens),'cases')
    s=np.load(d/'score.npy').astype(float)
    need(s.shape==(1620,15,11)and np.array_equal(s[:,0],s[:,1])and np.isfinite(s).all(),'scores')
    return a,s
def cohorts():
    yield 'bank',np.where(np.repeat(valid,4))[0],np.array([v['family']for v in sub])[valid],2
    yield 'new',test,family,1
def compare(v,idx,groups,n,match=False):
    a=v[idx].reshape(len(groups),2,n).mean(2)
    if match:
        ok=matched[idx].reshape(len(groups),2,n).all((1,2))
        a=a[ok];groups=groups[ok]
    return boot75(np.column_stack([a,a.mean(1)]),groups)
def mse(a):return (a*a).mean(-1)
def early(site):
    tile=np.zeros((1620,8,11,5),dtype='f4')
    prev=field('state',0,0)
    progress=[]
    for l in range(8):
        post=field('state',l,-2);h=field('state',l,-1)
        terms=[mse(post-prev),mse(h-post)]
        for j in range(3):
            masked=field('cut',l,j)
            need(np.array_equal(h[loc==0],masked[loc==0]),'causal prefix')
            terms.append(mse(h-masked))
        a=np.stack(terms,1)
        need(np.array_equal(a[loc<2,2],a[loc<2,3]),'edge count')
        tile[owner,l,loc]=np.sqrt(a)
        reports={}
        for key,idx,fam,n in cohorts():
            row=np.add.reduceat(a,start,axis=0)/lens[:,None]
            # Isolate positions with genuinely different edges.
            unique=np.add.reduceat(a*(loc>=2)[:,None],start,axis=0)/np.maximum(lens[:,None]-2,1)
            vv=unique[idx].reshape(len(fam),2,n,5)
            mask=(lens[idx].reshape(len(fam),2,n)>=3).all((1,2))
            v=vv[mask].mean(2)
            reports[key]=dict(mse=row[idx].mean(0).tolist(),long=int(mask.sum()),late=v.mean((0,1)).tolist(),
                prevMinusFirst=boot75(v[:,:,2]-v[:,:,3],fam[mask]))
        progress.append(reports)
        prev=h
    z=site['z'];zc=site['cut']
    need(np.array_equal(zc[lens<3,0],zc[lens<3,1]),'same masks')
    for key,idx,fam,n in cohorts():
        diff=(z[:,None]-zc)**2
        progress[-1][key]['B12']=diff[idx].mean(0).tolist()
        progress[-1][key]['B12prevMinusFirst']=[compare(diff[:,0,u]-diff[:,1,u],idx,fam,n) for u in (0,1)]
    return tile,progress
def normw():
    name='model.layers.12.mlp.down_proj.weight'
    path=jsonread(b.MODEL/'model.safetensors.index.json')['weight_map'][name]
    with safe_open(str(b.MODEL/path),framework='pt')as f:
        return f.get_tensor(name)[:,[14495,390]].float().norm(dim=0).numpy().astype(float)
def decoder(site,s):
    z=site['z'].astype(float);amp=z*normw()
    shift=center(s-s[:,:1])
    slopes=(shift[:,11::2]-shift[:,12::2])/.5
    effects=shift[:,2:4]
    train=np.flatnonzero(np.repeat(~valid,4))
    raw=shift[:,11::2]+shift[:,12::2]
    # Shared signed direction vs same-row finite-difference diagnostic.
    const=(effects[train]*(-amp[train,:,None])).sum(0)/np.square(amp[train]).sum(0)[:,None]
    x=pool(field('state',0,0));h=pool(field('state',7,-1))
    diag={}
    for key,ids,fam,n in cohorts():
        info=dict(count=len(fam),matched=int(matched[ids].sum()//(2*n)),families=len(set(fam)),error=mse(shift)[ids].mean(0).tolist(),
            dose=site['dose'][ids].mean(0).tolist(),flips=(s[ids].argmax(-1)!=s[ids,:1].argmax(-1)).sum(0).tolist(),
            interaction=float(np.linalg.norm((shift[:,4]-effects.sum(1))[ids])/np.linalg.norm(shift[ids,4])))
        info['matchedError']=mse(shift)[ids[matched[ids]]].mean(0).tolist()
        info['equalDose']=compare((mse(slopes)[:,0]-mse(slopes)[:,1]),ids,fam,n)
        for u,code in enumerate(['14495','390']):
            y=effects[:,u]
            d=slopes[:,u]
            values={}
            def gain(pred):
                v=mse(y[ids]-pred)
                return float(1-v.mean()/mse(y[ids]).mean())
            values['constant']=gain(-amp[ids,u,None]*const[u])
            values['pulse']=gain(-amp[ids,u,None]*d[ids])
            values['mean']=gain(y[train].mean(0))
            # Predict the derivative from training-family finite differences, not the held-out pulse.
            for name,xx in [('embedding',x),('hs8',h)]:
                K,c=kernel(xx[train].astype(float),xx[ids].astype(float))
                W=la.solve(K+5120*np.eye(len(K)),c.T,assume_a='pos').T
                W+=(1-W.sum(1,keepdims=True))/len(K)
                values[name]=gain(-amp[ids,u,None]*(W@d[train]))
                values[name+'Only']=gain(-(W@amp[train,u,None])*(W@d[train]))
            if n==2:values['otherFocus']=gain(-amp[ids,u,None]*d[ids^1])
            values['alias']=gain(-amp[ids,u,None]*d[donors[ids,2]])
            err=mse(shift)
            q=dict(gain=values,wrongMinusAlias=compare(err[:,9+u]-err[:,7+u],ids,fam,n,True),
                   offMinusAlias=compare(err[:,2+u]-err[:,7+u],ids,fam,n,True),
                   slopeEnergy=float(mse(d[ids]).mean()),evenRatio=float(np.linalg.norm(raw[ids,u])/np.linalg.norm(shift[ids,11+2*u]-shift[ids,12+2*u])),
                   pulseVsConstant=compare(mse(y+amp[:,u,None]*const[u])-mse(y+amp[:,u,None]*d),ids,fam,n))
            if n==2:q['offMinusFocus']=compare(err[:,2+u]-err[:,5+u],ids,fam,n)
            # Local gain measured only with symmetric pulses. Apply it to interventions not used to compute it.
            q['transfer']={}
            for ix,(label,arm)in enumerate([('focus',5),('alias',7),('wrong',9)],1):
                if ix==1 and n==1:continue
                j=ids if ix==1 else ids[matched[ids]]
                other=donors[j,ix]
                approx=(amp[other,u]-amp[j,u])[:,None]*d[j]
                actual=shift[j,arm+u]
                q['transfer'][label]=dict(pulseGain=float(1-mse(approx-actual).mean()/mse(actual).mean()),
                    meanCos=float((norm(d[j])*norm(d[other])).sum(1).mean()))
            q['aliasDirectionGap']=compare(((norm(d)*norm(d[donors[:,2]])).sum(1)-(norm(d)*norm(d[donors[:,3]])).sum(1)),ids,fam,n,True)
            info[code]=q
        combined=-(slopes*amp[:,:,None]).sum(1)
        info['jointGain']=float(1-mse(shift[ids,4]-combined[ids]).mean()/mse(shift[ids,4]).mean())
        # The dense GPU runner uses sham donors as padding. Never count them as observations.
        for item in ['dose','flips','error','matchedError']:
            if n==1:info[item][5:7]=[None,None]
            if item!='matchedError':info[item][9:11]=[None,None]
        diag[key]=info
    return shift,diag

def main():
    check_write(ROOT75,150*2**20)
    AT.mkdir(exist_ok=True)
    site,nat=check75('native1')
    tile,progress=early(site)
    nshift,base=decoder(site,nat)
    save(AN/'base.json',dict(progress=progress,native=base))
    if 'base' in sys.argv:return
    site2,fp=check75('float1')
    need(np.array_equal(site['z'],site2['z']),'z')
    fshift,prec=decoder(site2,fp)
    prev=np.load(OUT/'precision2/local/resolution.npz')
    ref=prev['score'][:,[0,23]]
    replay=np.abs(fp[prev['ids']][:,[0,2]]-ref).max()
    oldscore=np.load(GL/'p4572/main/field.npz')['score'].reshape(284,11)
    drift={k:dict(agree=int((nat[i,0].argmax(1)==fp[i,0].argmax(1)).sum()),n=len(i),mse=float(mse(center(nat[i,0]-fp[i,0])).mean()))for k,i,_,_ in cohorts()}
    drift.update(testAgainst72=int((nat[test,0].argmax(1)==oldscore.argmax(1)).sum()),maxOldFP32=float(replay))
    report=dict(drift=drift,progress=progress,native=base,float=prec,norm=normw().tolist(),position=jsonread(AN/'position.json'),kernel=jsonread(AN/'kernel.json'))
    save(AN/'report.json',report)
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    meta=[]
    z=site['z'];cut=site['cut']
    data=np.column_stack([tile.reshape(1620,-1),z,cut.reshape(1620,-1),nshift.reshape(1620,-1),fshift.reshape(1620,-1)]).astype('<f4')
    need(data.shape==(1620,778)and np.isfinite(data).all(),'tiles')
    data.tofile(AT/'tiles.bin')
    for i,v in enumerate(data):
        source=sub[i//4]if i<1336 else cases[i-1336]
        meta.append(dict(id=source['code'],label=source['names'][i%4//2]if i<1336 else source['name_text'],
            pieces=[tok.decode([u])for u in spans[i]],token=spans[i],eligible=bool(valid[i//4])if i<1336 else True,
            match=bool(matched[i]),wrong=int(donors[i,3])if matched[i]else None,sha=hashlib.sha256(v).hexdigest()))
    board=dict(schema='joint.v1',snapshot=jsonread(NATIVE.parent/'offline_plan.json')['snapshot']['model_snapshot'],arms=NAMES,rows=meta,report=report)
    save(AT/'board.json',board)
    print(sha(AT/'board.json'),drift)
if __name__=='__main__':
    with threadpool_limits(limits=4):main()
