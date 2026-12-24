from p4593_heads import *
def trace(d,p):
    w=p['W'];s=np.load(d/'scores.npz')
    Z=lambda z:z-z[:,:1,:1]
    def err(z):return linear(z,w)-z[:,3:,3:]
    def dot(x,y):return (x*y).reshape(30,-1).sum(1)
    def share(x,y):return ci((WTS@dot(x,y))/(WTS@dot(y,y)))
    def energy(x,y):return ci((WTS@dot(x,x))/(WTS@dot(y,y)))
    z=cent(s['before'].astype(float).reshape(360,6,6,11))
    out=cent(s['y'].astype(float).reshape(360,6,6,11))
    final=local(d,39)[5]
    ef=err(final);eo=err(out)
    need(np.max(abs(Z(z)))<.0001,'B8 before')
    stages={};budgets={};allerr={};quality=[];bands={}
    selection=['fixed','query','questionKey','rest','gate','up']
    def frame(v):
        return dict(total=energy(err(v),Z(v)[:,3:,3:])[0],inter=energy(dc(err(v)),dc(v[:,3:,3:]))[0],mse=float((err(v)**2).mean()),interactionMSE=float((dc(err(v))**2).mean()))
    for l in range(8,40):
        raw,mass,equal,attn,mlp,y,base,bq,g,u=local(d,l)
        components=[base,bq-base,equal-bq,attn-equal,g,u]
        quality.append([float(abs(y-z-attn-mlp).max()),float(abs(Z(mlp-g-u)).max()),float(abs(Z(y-z-sum(components))).max())])
        rec=dict(B=l,**frame(y))
        for k,a in zip(selection,components):
            term=err(a)
            rec[k]=float((term*ef).sum()/(ef*ef).sum())
            if k not in allerr:allerr[k]=np.zeros_like(term)
            allerr[k]+=term
        for k,a in zip(['raw','massChange','scaleChange','write','mlp'],[raw,mass-raw,equal-mass,equal,mlp]):
            term=err(a)
            if k not in allerr:allerr[k]=np.zeros_like(term)
            allerr[k]+=term
        if l==8:
            stages['first']={k:frame(v)for k,v in zip(['raw','mass','equal','attention','mlp','post'],[raw,mass,equal,attn,mlp,y])}
        rec['step']=sum(rec[k]for k in selection)
        rec['stepNorm']=float((err(y-z)**2).sum()/(ef**2).sum())
        band='8-19' if l<20 else '20-25' if l<26 else '26-31' if l<32 else '32-39'
        if band not in bands:bands[band]=err(y-z)
        else:bands[band]+=err(y-z)
        stages[str(l)]=rec
        z=y
    residual=sum(allerr[k]for k in selection)-ef
    need(np.max(quality)<.001 and np.linalg.norm(residual)/np.linalg.norm(ef)<.0002,'closure')
    def metrics(v):
        return dict(signed=share(v,ef),energy=energy(v,ef),inter=share(dc(v),dc(ef)),improvementIfExact=ci(1-(WTS@loss(ef-v))/(WTS@loss(ef))))
    for k,a in {**allerr,**bands}.items():budgets[k]=metrics(a)
    # Final lens and true logsumexp differ in scale. Measure angular agreement only.
    cosine=lambda a,b:ci((WTS@dot(a,b))/np.sqrt((WTS@dot(a,a))*(WTS@dot(b,b))))
    report=dict(steps=stages,budget=budgets,readout=frame(out),alignment=cosine(ef,eo),interAlignment=cosine(dc(ef),dc(eo)),maxima=np.max(quality,axis=0).tolist(),residual=float(np.linalg.norm(residual)/np.linalg.norm(ef)))
    save(D/'trace.json',report)
    print('closure',report['maxima'],report['residual'],report['alignment'])
    for k,a in budgets.items():print(k,np.round(a['signed'],3),round(a['energy'][0],3),round(a['improvementIfExact'][0],3))
    print('layer NRMSE squared',[(l,round(stages[str(l)]['total'],3),round(stages[str(l)]['inter'],3))for l in [8,12,16,19,20,25,26,31,32,36,39]])
if __name__=='__main__':trace(*start(sys.argv[1]))
