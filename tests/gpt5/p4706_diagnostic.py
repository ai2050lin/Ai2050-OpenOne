from p4706_score import *
def diagnostic(tag):
    root=R/tag[0]
    doc=read(R/f'{tag}.json')
    z=dict(np.load(root/'test.npz'))
    t=targets(z)
    pred=predict(dict(np.load(root/'pred.npz')))
    train=terms(response(np.load(prev05/tag[0]/'train.npz')))
    both=doc['train']+doc['rows']
    tmpl=train.reshape(32,16,-1).mean(0)[[frames.index(x['frame'])for x in both]]
    sign=np.array([1 if v['ids'][-11]==v['ids'][v['lo']-4]else -1 for v in both])
    ss=sign[:512,None]*sign[None,:]
    def error(y,p,base):
        return 1-total(sq(y-p))/total(sq(y-base))
    def delta(x):
        ix=np.flatnonzero((np.arange(512)&2)==0)
        return (x[ix]-x[ix^2])/2
    stats={}
    for k in [0,8,14]:
        gram=np.load(root/f'g{k}.npy').astype(float)
        # Replicate the frozen kernel exactly: positions 5: also include the two name contrasts.
        name=gram[:4].mean(0);m=gram[5:].mean(0)
        g=(name+gram[4]+m)/3
        idx=np.arange(512)^1;pair=np.arange(1024)^1
        diff=m-m[idx]-m[:,pair]+m[idx][:,pair]
        def scaled(x):return x/max(1e-5,np.diag(x).mean())
        c=gram[11:].mean(0)
        static=scaled(c)+scaled(name)
        add=.5*scaled(diff)+.25*scaled(g)+.25*scaled(g*g)
        combo=.25*scaled(c*g)
        clean=gram[5:11].mean(0)
        gc=(name+gram[4]+clean)/3
        dc=clean-clean[idx]-clean[:,pair]+clean[idx][:,pair]
        arms=dict(full=(static+combo)*ss+add,unoriented=static+combo+add,
                  names=static*ss,rest=add,
                  sixOnly=(static+.25*scaled(c*gc))*ss+.5*scaled(dc)+.25*scaled(gc)+.25*scaled(gc*gc),
                  oldSix=gc+gc*gc+scaled(dc))
        vals={}
        for method,h in arms.items():
            p=split(tmpl[512:]+solve(h,train-tmpl[:512]))
            if method=='full':assert np.max(np.abs(p['J']-pred['h'+str(k)]['J']))<1e-4
            vals[method]={}
            for key in ['J','d']:
                vals[method][key]=error(t[key],p[key],pred['mean'][key])
                vals[method][key+'_delta']=error(delta(t[key]),delta(p[key]),0)
        tab={}
        for method,x in vals.items():
            tab[method]={key:ci(r)for key,r in x.items()}
            tab[method].update({'gap_'+key:ci(vals['full'][key]-r)for key,r in x.items()})
        stats[str(k)]=tab
    p=pred['h14'];d=p['u']*np.sqrt(sq(p['d']))
    def project(r,u):return r-(r*u).sum(1,keepdims=True)*u
    a=p['a'];pr=project(p['r'],p['u'])
    options=dict(full=p['rebuild'],const=pred['mean']['a']*d,ad=a*d,
        oracle_d=a*t['d']+project(p['r'],t['u']),oracle_a=t['a']*d+pr,
        oracle_r=a*d+t['r'],direct=p['J'])
    results={k:error(t['J'],v,pred['mean']['J'])for k,v in options.items()}
    oracle={k:ci(v)for k,v in results.items()}
    oracle.update({j+'-'+k:ci(results[j]-results[k])for j,k in [('ad','const'),('full','ad'),('full','direct'),('full','const')]})
    j,b=unit(deriv(z,'A')),unit(deriv(z,'B'))
    i=np.flatnonzero((np.arange(512)&2)==0)
    aa,ab,ba,bb=j[i],b[i],b[i^2],j[i^2]
    x,y,w=[total(sq(u))for u in [aa+ab-ba-bb,aa-ab+ba-bb,aa-ab-ba+bb]]
    unitized={k:ci(v/(x+y+w))for k,v in zip(['receiver','input','joint','gap'],[x,y,w,x-y])}
    result=dict(compare=stats,oracle=oracle,unit=unitized)
    write(R/f'{tag}_diag.json',result)
    print(tag,'norm gap',unitized['gap'])
    for k,item in stats.items():print(k,[(m,round(z['J'][0],4),round(z['gap_J'][1],4))for m,z in item.items()])
    print('replace',[(k,round(v[0],4))for k,v in oracle.items()])
    return result
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:diagnostic(tag)
