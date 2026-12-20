"""Same machine reconstruction plus separate equations for contrasts, matches and native unit scores."""
from p4490_base import *
import p4473_verify as audit,p4490_relay as relay,p4490_alias as alias
import p4490_precision as precision,p4490_units as units

def near(a,b0):
    need(np.allclose(a,b0,atol=1e-9,rtol=1e-7),'metric')
def I(v):return np.stack([v[::8]+v[6::8]-v[2::8]-v[4::8],v[1::8]+v[7::8]-v[3::8]-v[5::8]],1)
def norm2(v):return (v*v).sum()
def R(a,p):return 1-norm2(a-p)/norm2(a)
def readout():
    m=np.load(precision.D/'precision.npz');p=read(precision.D/'conclusion.json');r=read(relay.D/'conclusion.json')
    n=0
    for mode in m.files:
        y=m[mode][:,:,:11].astype(np.float64)
        y=y-y.sum(-1,keepdims=True)/11
        for i,frame in enumerate(FRAMES):
            x=y[680*i:680*i+680]
            for j,l in enumerate(['5','20']):
                base0=3+10*j
                odd=(x[:,base0+1:base0+10:2]-x[:,base0:base0+10:2])/2
                even=x[:,base0:base0+2].mean(1)-x[:,1]
                for key,fn in [('single',lambda x:x),('interaction',I)]:
                    live,wrong,direct,one,two=[fn(odd[:,k]) for k in range(5)]
                    v=fn(x[:,1]-x[:,2]);e=fn(even)
                    for obj in [p[frame][mode][l][key]]+([r[frame][l][key]['Y']] if mode=='native' else []):
                        near(obj['sum_heads'][0],R(live,one+two))
                        near(obj['net'][0],(v*(live-wrong)).sum()/norm2(v))
                        near(obj['even'][0],norm2(e)/(norm2(e)+norm2(live)))
                        near(obj['R'][0],R(live,direct))
                        n+=1
    return n

def aliases(mod):
    scores=np.load(mod.D/('scores.npz' if mod==alias else 'results.npz'))
    a=read(mod.D/'conclusion.json')
    x=np.load(effect.D/'scores.npy')
    y=x[:,0,:11].astype(float)-x[:,2,:11].astype(float)
    y-=y.mean(-1,keepdims=True)
    count=0
    for i,frame in enumerate(FRAMES):
        sl=slice(i*680,(i+1)*680)
        for k,pred in zip(scores['methods'],scores['pred']):
            u=a[frame][k];M=scores[frame+'_'+k]
            # Match by two sums inside alphabetically independent permutations, without using array order.
            rng=np.random.default_rng(4490+i)
            rm,cm=rng.permutation(170),rng.permutation(170)
            S=M[rm,:][:,cm]
            joint=0;hit=0.
            for row,true in enumerate(rm):
                col=int(np.where(cm==true)[0][0])
                if ((S[row]>=S[row,col]-1e-12).sum()==1 and (S[:,col]>=S[row,col]-1e-12).sum()==1):joint+=1
            for g in range(85):
                h=np.where(rm//2==g)[0];t=np.where(cm//2==g)[0]
                z=S[np.ix_(h,t)];same=rm[h,None]==cm[t][None]
                gap=z[same].sum()-z[~same].sum()
                hit+=.5 if abs(gap)<1e-12 else float(gap>0)
            need(joint==u['mutual'] and hit==u['n' if mod==alias else 'correct'],'matching')
            near(u['functional']['record']['R'][0],R(y[sl],pred[sl]))
            near(u['functional']['interaction']['R'][0],R(I(y[sl]),I(pred[sl])))
            count+=1
    return count

def selected(q):
    k,ix,si,pos=slots(q);n=np.bincount(si)
    worst=0.;prod=0.
    for l in units.LS:
        u=np.load(units.D/f'b{l}.npz')
        z=audit.bits(u['z']).astype(float);g=audit.bits(u['g']).astype(float);x=audit.bits(u['u']).astype(float)
        z0=g/(1+np.exp(-g))*x
        prod=max(prod,np.linalg.norm(z[:,:units.K]-z0)/np.linalg.norm(z0))
        w=np.zeros((2,z.shape[1]))
        for h0,link in zip(HEAD,u['links'].astype(float)):
            a=np.load(span.D/f'b{h0}.npz')['norm'].astype(float)
            group=np.add.reduceat(z*a,np.r_[0,n.cumsum()[:-1]],axis=0)/n[:,None]
            d=group[:188:4]-group[2:188:4]
            e=group[1:188:4]-group[3:188:4]
            w[0]+=(link*link).sum(1)*(d*e).sum(0)
            w[1]+=(link*link).sum(1)*((d*d+e*e)/2).sum(0)
        ref=u['scores'][:,u['ids'].ravel()].astype(float)
        worst=max(worst,float(np.linalg.norm(w-ref)/np.linalg.norm(ref)))
    need(worst<1e-4 and prod<.01,'selected')
    return dict(max_relative_scores=worst,max_relative_native_product=float(prod))

@threadpool_limits.wrap(limits=4)
def main():
    disk(BASE);prior90()
    stages={}
    for mod in [relay,alias,precision,units]:
        tag=mod.ROOT.name
        stages[tag]=audit.stage(mod)
        _,q,s=mod.design()
        need(read(mod.D/'selection.json')==s,'selection')
        report,table,summary=mod.score(q,s,False)
        need(read(mod.D/'conclusion.json')==report and lines(mod.D)==table,'rebuild '+tag)
        src.write_csv(mod.D/'cases.csv',table);src.write_csv(mod.D/'pairs.csv',summary)
    need(stages['precision']['end']<stages['units']['start'],'serial')
    need(stages['precision']['index']==file_sha(precision.D/'index.json') and
         stages['alias']['index']==units.PAR and stages['relay']['index']==precision.PAR,'source')
    out=dict(stages=stages,reference=REF90,bytes=sum(s['bytes'] for s in stages.values()),
        script=file_sha(HERE/'p4490_verify.py'),scope='same-node local, no central registration',
        metrics=readout(),methods=aliases(alias)+aliases(units),selection=selected(q))
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'audit drift')
    print(parent.now(),out['selection'],out['metrics'],out['methods'],out['bytes'],'verified',file_sha(dest))

if __name__=='__main__':main()
