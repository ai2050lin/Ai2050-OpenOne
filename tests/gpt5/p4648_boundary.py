"""Separate forecast failures of the natural score vector and of the intervention."""
from p4648_base import *

def analyze(tag):
    path=valid48(tag)
    d=np.load(path/'pred.npz');truth=np.load(path/'test.npz')
    a,b=d['chords'][:,:2].T
    rows=read(X/'panel.json')['rows']
    fam=np.array([rows[i]['family'] for i in a])
    out={}
    for name in ['D','E']:
        y=centre(truth[name].astype(float))
        base,after=y[:,:,0],y[:,:,1]
        actual=after-base
        u,v=base.argmax(2),after.argmax(2)
        event=u!=v
        z=d[name+'_h14']
        x0=z[:,:2]
        sym=lambda x:np.stack([x,-x],axis=1)
        w=sym(z[:,3]-z[:,2])
        k=['zd'] if name=='D' else ['zd','ze']
        args=dict(forecast=(x0,w),trueStart=(base,w),trueEffect=(x0,actual),meanStart=(x0.mean(1,keepdims=True)+(base-base.mean(1,keepdims=True)),actual),
            trueMean=(base.mean(1,keepdims=True)+(x0-x0.mean(1,keepdims=True)),actual))
        for key in k:
            z=d[key]
            args['withGraph_'+key]=(base,sym(z[b]-z[a]))
        info={}
        for key,(start,delta) in args.items():
            j=start.argmax(2);l=(start+delta).argmax(2)
            good=(j==u)&(l==v)
            info[key]=dict(hit=int(sum((good&event).ravel())),fp=int(sum(((j!=l)&~event).ravel())))
        gap=np.diff(np.sort(base,axis=-1)[...,-2:],axis=-1)[...,0]
        out[name]=dict(flips=int(event.sum()),near=int(sum((event&(gap<=.25)).ravel())),
            offTopTwo=int(sum((event&(np.argsort(base,axis=-1)[...,-2]!=v)).ravel())),
            even=ratio(fam,sq(actual.mean(1)),sq(actual).mean(1)),schemes=info)
    write(X/(tag+'_boundary.json'),out);print(tag,out)
if __name__=='__main__':
    check_write(X,1<<23)
    analyze(sys.argv[1])

