"""Secondary frozen views and decomposition diagnostics."""
from p4708_evaluate import *
def extra(tag):
    f=R/tag[0]
    doc=read(R/f'{tag}.json')
    a=dict(np.load(f/'endpoints.npz'))
    cal=np.load(f/'cal.npy').argmax(1).reshape(32,3)
    res={}
    for tri in [False,True]:
        label='near'if tri else 'binary'
        p='three' if tri else label
        ix=np.arange(288)+256 if tri else np.arange(256)
        t,u=pair(doc,cal,tri)
        y=res[label]={}
        for l in ['8','14']:
            z=np.load(f/f'geometry{l}.npz')
            d={k:center(a[l+'o'+k][ix].astype(float)-a[l+'o0'][ix])for k in 'PRFNZ'}
            h=d['I']=d['F']-d['P']-d['R']
            out=y[l]={}
            def act(v):return div(total(v),total(np.ones(len(ix))))
            for code,delta in d.items():
                q=out[code]=dict(rms=ci(np.sqrt(act(sq(delta)/11))),
                    length=ci(np.sqrt(div(total(sq(delta)),total(sq(d['F']))))),
                    projection=ci(div(total(delta*d['F']),total(sq(d['F'])))))
                if code in 'PRF':
                    length=z[p+{'P':'p','R':'r','F':'d'}[code]]
                    q['secant']=ci(np.sqrt(div(total(sq(delta)),total(sq(length)))))
            out['PscaledOverR']=ci(np.sqrt(div(total(sq(d['P']))*total(sq(z[p+'r'])),total(sq(d['R']))*total(sq(z[p+'p'])))))
            out['Pshapley']=ci(div(total((d['P']+.5*h)*d['F']),total(sq(d['F']))))
            if tri:
                families=np.array([r['fam']for r in doc['near']])
                for j in range(3):
                    mask=(t!=u)&(families==j)
                    out[str(j)]=dict(n=counts(mask))
                    for code in 'PRF':
                        margin=d[code][np.arange(len(t)),u]-d[code][np.arange(len(t)),t]
                        out[str(j)][code]=ci(div(total(margin*mask),total(mask)))
            print(tag,l,label,'P frac,projection,R projection,I norm, per length ratio',np.round([out['Pshapley'][0],out['P']['projection'][0],out['R']['projection'][0],out['I']['length'][0],out['PscaledOverR'][0]],4))
    write(R/(tag+'_extra.json'),res)
def intersection():
    mask=np.logical_and.reduce([[len(set(v))==3 for v in np.load(R/t[0]/'cal.npy').argmax(1).reshape(-1,3)]for t in MODELS])
    print('joint',mask.sum())
    out={'ids':np.flatnonzero(mask).tolist()}
    for tag in MODELS:
        f=R/tag[0]
        z=np.load(f/'endpoints.npz')
        t=third(z['base'][256:],z['14oF'][256:])
        pred=np.load(f/'pred.npz')['288ctx14']
        out[tag]=detect(t,third(pred[:,:11],pred[:,11:22]),mask.repeat(9))
        # Auxiliary (not the main denominator): mean of train gaps vs gap of average profile.
        old=np.load(prev07/tag[0]/'endpoints.npz')
        ix=256+np.array([i for i,r in enumerate(read(prev07/(tag+'.json'))['three'])if r['mode']=='near'])
        mu=third(old['base'][ix],old['14whole'][ix])['boundary'].mean()
        forecast=third(pred[:,:11],pred[:,11:22])['boundary']
        out[tag]['gapVsMeanGap']=ci(1-div(total((forecast-t['boundary'])**2),total((t['boundary']-mu)**2)))
    write(R/'intersection.json',out)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:extra(tag)
    if not sys.argv[1:]:intersection()
