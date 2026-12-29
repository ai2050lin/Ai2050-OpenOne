"""Exploratory checks after Qwen/GLM, not new primary tests."""
from p4738_score import *
def run(tag):
    d=R/tag;names=read(d/'arms.json');s=np.load(d/'scores.npz');m=np.load(d/'map.npz');f=np.load(d/'three.npz');e=np.load(d/'early.npz')
    l=s['logits'].astype(float);Y=l-l.mean(-1,keepdims=True);x={k:Y[i]-Y[10]for i,k in enumerate(names)}
    a,b=x['J_gate'],x['J_up'];c=x['J_both']
    def share(h):return float(np.sum(h)/np.sum(sq(c)))
    g,u=m['gu'].astype(float).transpose(2,0,1)
    t=int(m['j']);z=m['z'][:,:,t].astype(float)
    I=z[10]-z[2]-z[3]+z[1];H=f['value'][:,0,2].astype(float)
    ig=g[10]-g[2]-g[3]+g[1];iu=u[10]-u[2]-u[3]+u[1]
    v=np.array([(u[10]-iu)*ig,(g[10]-ig)*iu,ig*iu])
    r=I-H;err=np.max(abs(v.sum(0)-r));assert err<.01
    # Isolate transfer of differential response, stripping the test frame means post hoc.
    def dm(p):return p-p.reshape(288,2).mean(0)[np.arange(576)%2]
    out=dict(clamp=[share(sq(a)),share(sq(b)),share(2*(a*b).sum(-1)),1-share(sq(a+b))],
         anti=int(((a*b).sum(-1)<0).sum()),curv=(v@r/(r@r)).tolist(),err=float(err),byLayer={})
    tr=np.load(d/'train.npz');av=e['mean'][0];delta=z[10]-z[1]
    for k in ['0','8','14']:
        pg,pu=(e['p'+k][:,0,:2]+e['p'+k][:,0,2:]).T
        dg=g[10]-g[1];du=u[10]-u[1]
        dz=(g[1]+pg)*(u[1]+pu)-g[1]*u[1]
        pred=e['c'+k][:,0,2]
        out['byLayer'][k]=dict(dm=[gain(dm(v),dm(q))for v,q in [(dg,pg),(du,pu),(delta,dz),(I,pred)]],
            zero=[gain(v,q) for v,q in [(dg,pg),(du,pu),(delta,dz),(I,pred)]],
            errorG=share(sq(x['g'+k]))if k=='14' else None,errorU=share(sq(x['u'+k]))if k=='14'else None)
    out['loss']=dict(add=share(sq(x['semanticadd'])),C=share(sq(x['semanticC'])),early=share(sq(x['both14'])),three=share(sq(x['boththree'])))
    out['flips']={k:int(sum(l[names.index(k)].argmax(1)!=l[10].argmax(1)))for k in ['semanticadd','semanticA','semanticC']}
    write(R/(tag+'_extra.json'),out);print(tag,out['clamp'],out['curv'],out['byLayer']['14'],out['loss'],out['flips'])
if __name__=='__main__':
    for tag in MODELS:run(tag)
