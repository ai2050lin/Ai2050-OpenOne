from p4656_analysis import *
def probe(tg):
    p=inputs(tg,3);o={};length=lengths(tg)
    j=read(p/'design.json')
    for k in blocks:
        z=np.load(p/f'probe{k}.npz');gram=z['gram']
        assert np.max(abs(np.diagonal(gram,axis1=-2,axis2=-1)-1))<1e-6
        assert sorted(j['perm'])==list(range(38))
        for loc,h in zip(['terminal','name'],gram):
            a=h[...,0,:]
            stats={'det':a[...,1],'adj':a[...,2],'both':a[...,3],'other':a[...,4],'alias':a[...,5],'wrong':a[...,6],
             'sameTail':a[...,4]-(a[...,1]+a[...,2])/2,'align':a[...,5]-a[...,6]}
            output={}
            for key,v in stats.items():
                d=v.mean(1)
                output[key]=dict(actual=ci(d[0]),permuted=ci(d[1]),adv=ci(d[0]-d[1]),
                    length=bootstrap(d[0,length],g[length]),rice=d[:,20].tolist(),
                    objective=[ci(w)for w in v[0]],perObjective=[ci(w)for w in v[1]])
            o[loc+str(k)]=output
    write(B/(tg+'_probe.json'),o)
    for u in ['terminal','name']:
        for k in blocks:
            a=o[u+str(k)]
            print(tg,u,k,*[np.round(a[key]['actual'][0],3)for key in ['det','adj','other','alias','wrong']],a['sameTail']['actual'],a['align']['actual'],a['align']['adv'])
def margin(v):return v[...,1]-np.delete(v,1,-1).max(-1)
def rms(x):return float(np.sqrt((avg@x).mean()))
def sq(v):return (v*v).reshape(38,-1).mean(-1)
def swap(tg):
    p=inputs(tg,4);spec=read(p/'conditions.json')
    y=np.load(p/'effects.npy').astype(float)
    out={}
    for method,f0 in [('margin',margin),('all',lambda v:v-v.mean(-1,keepdims=True))]:
        for i,lang in enumerate(languages):
            a=f0(y[:,i])
            for axis,bit in enumerate([2,1]):
                tr=a[0][:,np.arange(4)^bit]-a[0]
                v=sq(tr)
                for k in [8,14,26]:
                    d=[a[spec.index([k,axis,j])]-a[0]for j in [1,2,3]]
                    out[f'{method}_{lang}_{axis}_{k}']=dict(truthRms=rms(v),interaction=rms(sq(d[2]-d[0]-d[1])),
                        adv=rec(v,v+sq(tr-d[0])-sq(tr-d[1])),R=[rec(v,sq(tr-m))for m in d+[d[0]+d[1]]],
                        rice=[t[20].tolist()for t in [tr]+d])
    write(B/(tg+'_swap.json'),out)
    for key,v in out.items():
        if key.startswith('margin'):print(tg,key,np.round([r[0]for r in v['R']],3),v['adv'])
def rescue(tg):
    p=inputs(tg,5);spec=read(p/'spec.json')
    y=np.load(p/'scores.npy').astype(float);raw=np.load(p/'square.npy')
    out={}
    for method,f0 in [('margin',margin),('all',lambda v:v-v.mean(-1,keepdims=True))]:
        for i,lang in enumerate(languages):
            a=f0(y[:,i]);d={key:sq(z-a[0])for key,z in zip(spec,a)}
            er=d['erase'];assert rms(er)>.005
            z=dict(erase=rms(er),R={key:rec(er,v)for key,v in d.items()},rms={k:rms(v)for k,v in d.items()},
                rice={k:v[20].tolist()for k,v in zip(spec,a)})
            for u,v in [('alias','wrong'),('alias','sameNorm'),('alias','mean'),('hs8','mean'),('hs8','form'),('hs8','alias')]:
                z[u+'_'+v]=rec(er,er+d[u]-d[v])
            out[method+'_'+lang]=z
            if method=='margin':
                s0=read(B/(tg+'_predictions.json'))['joint13'][lang]['single']
                for m in ['mean','hs8','form']:
                    x=rec(raw[1,i*38:i*38+38].mean(1),raw[spec.index(m),i*38:i*38+38].mean(1))
                    assert abs(s0[m][0]-x[0])<.0001
            print(tg,method,lang,round(z['erase'],6),[h[0]for h in z['R'].values()],z['alias_wrong'],z['alias_sameNorm'],z['alias_mean'],z['hs8_mean'])
    write(B/(tg+'_rescue.json'),out)
if __name__=='__main__':
    import sys
    for tg in sys.argv[2:]or tags:
        {'probe':probe,'swap':swap,'rescue':rescue}[sys.argv[1]](tg)
