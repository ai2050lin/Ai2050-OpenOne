from p4707_score import *
def analyze(tag):
    f=R/('strict_'+tag[0]);z=np.load(f/'strict.npz')
    root=R/tag[0]
    ep=np.load(root/'endpoints.npz')
    ids=z['ids'];doc=read(R/f'{tag}.json')
    cal=np.load(root/'cal.npy').argmax(1).reshape(32,3)
    out={}
    assert np.max(abs(z['base']-ep['base'][ids]))<.005
    for l in ['8','14']:
        out[l]={}
        for mode,sel,prefix in [('binary',slice(256),'binary'),('near',slice(256,None),'three')]:
            i=ids[sel];t=np.arange(len(i))
            rows=[(doc['binary']+doc['three'])[j]for j in i]
            q=np.load(f/f'{prefix}{l}.npz')
            labels=np.array([r['slot']for r in rows])
            opts=np.array([cal[r['g'],r.get('order',[0,2] if r.get('lo',0)<r.get('reflo',0) else [2,0])]for r in rows])
            eq=opts.min(1)!=opts.max(1)
            def margin(x):
                return (x[t,opts[t,labels]]-x[t[:,None],opts].mean(1))*opts.shape[1]/(opts.shape[1]-1)
            def value(y):return ci(total(y*eq)/total(eq))
            v=out[l][mode]={}
            nat=z['base'][sel];full=ep[l+'whole'][i];a=margin(nat)
            for nm in ['zero','tiny','shuffle']:
                y=z[l+nm][sel]
                diff=center(y-ep[l+'drop'][i])
                d=center(nat-y)
                x=v[nm]=dict(loss=value(a-margin(y)),net=value(margin(z[l+'shuffle'][sel])-margin(y)),
                    maxMain=float(abs(y-ep[l+'drop'][i]).max()),rmsMain=float(np.sqrt(np.mean(diff**2))),
                    rms11=float(np.sqrt(np.mean(d**2))),flips=int((y.argmax(1)!=nat.argmax(1)).sum()),
                    projection=ci(total(d*center(nat-full))/total(sq(center(nat-full)))))
                if nm!='shuffle':
                    x['ratio']=float(np.linalg.norm(q[nm])/np.linalg.norm(q['base']))
                    x['accuracy']=float((q[nm].argmax(1)==labels).mean())
                    if nm=='tiny':assert x['accuracy']==1/opts.shape[1] and x['ratio']<.005
                    else:assert x['ratio']<1.e-5
            den=total((a-margin(full))*eq)
            if ci(den)[1]>0:
                v['share']=ci(total((margin(z[l+'shuffle'][sel])-margin(z[l+'zero'][sel]))*eq)/den)
            print(tag,l,mode,'zero',v['zero']['ratio'],'net',np.round(v['zero']['net'],4),'flip',v['zero']['flips'],'tiny',v['tiny']['accuracy'])
    write(R/f'{tag}_null.json',out)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:analyze(tag)
