"""Evaluate sealed forecasts. All repeated conditions cluster by object pair."""
from p4678_panel import *
from itertools import product
panel=read(B/'panel.json')['test']
y=np.repeat([[r['outer'],r['inner']] for r in panel],2,axis=0)
ii=np.arange(160)
valid=y[:,0]!=y[:,1]
alln=np.ones(160,bool)
gold=np.tile(y,(1,4))
sample=np.random.default_rng(4678).multinomial(40,np.full(40,1/40),20000)
swap=np.arange(8)^1
sectors={'short':slice(0,2),'padded':slice(2,4),'near':slice(4,6),'far':slice(6,8),'both':slice(4,8)}
S=sectors['both']


def mean(x):
    return np.asarray(x).reshape(160,-1).mean(1)


def stat(x,mask=alln,den=None,R=False):
    def tally(v):
        z=(mean(v)*mask).reshape(40,4).sum(1)
        return np.r_[z.sum(),sample@z]
    r=tally(x)/tally(np.ones(160) if den is None else den)
    if R:r=1-r
    return [float(r[0]),*np.quantile(r,[.0125,.9875]).tolist()]


def col(x):
    return x-x.mean(-1,keepdims=True)


def indiv(x):
    return x-x.reshape(80,2,*x.shape[1:]).mean(0)[ii%2]


def margin(x):
    return x[ii,:,y[:,1]]-x[ii,:,y[:,0]]


def signal(x):
    m=margin(x)
    return (m[:,1::2]-m[:,::2])/2


def grid(x):
    return np.asarray(x[:1280],float).reshape(160,8,*x.shape[1:])


def load(tag):
    d=B/tag[0]
    for path in [d,B/(tag[0]+'t')]:
        for file,h in read(path/'done.json').items():
            assert sha(path/file)==h
    assert sha(d/'pred.npz')==read(d/'forecast.json')['digest']
    z=np.load(d/'scores.npy')
    rows=read(B/f'{tag}_test.json')
    anon=z[1280:].reshape(-1,8,11)[[r['end']-r['start']-1 for r in rows[:1280:8]]]
    a={k:grid(v) for k,v in np.load(d/'arms.npz').items()}
    p={k:grid(v) for k,v in np.load(d/'pred.npz').items()}
    tr=np.load(d/'last.npy',mmap_mode='r')
    vec=np.load(U/(tag[0]+'t')/'operations.npz')['direct'].astype(float)
    proj=np.stack([grid(h@vec)/(vec@vec) for h in tr])
    return d,grid(z),anon,a,p,proj,grid(tr[28]),vec


def verify_controls(z,anon):
    ok=z.argmax(2)==gold
    unknown=anon.argmax(2)==gold
    out={}
    for name,f in sectors.items():
        good=ok[:,f].all(1)
        eligible=valid&good&~unknown[:,f].all(1)
        out[name]=dict(all=int((good&valid).sum()),anon=int((unknown[:,f].all(1)&valid).sum()),
                same=int((good&~valid).sum()),names=ii[eligible].tolist(),n=int(eligible.sum()),
                groups=int(eligible.reshape(40,4).any(1).sum()),accuracy=stat(ok[:,f],valid),
                direct=stat(signal(z[:,f]),valid))
    return out


def risk(z):
    y0=z[ii[:,None],np.arange(8),gold]
    alt=z.copy()
    np.put_along_axis(alt,gold[:,:,None],-np.inf,2)
    return y0-alt.max(2)


def cosine(x,y):
    return (x*y).sum(-1)/(1e-15+np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1))


def r2(x,y):
    return stat((x-y)**2,den=y**2,R=True)


def forecast(p,z,a,h,vec,tag):
    dev=B/(tag[0]+'t')
    base=np.load(dev/'scores.npy')[:768].astype(float)
    mu=col(np.load(dev/'arms.npz')['111']-base).mean(0)
    dx=col(a['111']-z)
    truth=h[:,swap]-h
    alpha=truth@vec/(vec@vec)
    sign=np.array([1,-1]*4)
    out={}
    residuals={}
    for key,v in p.items():
        b=v[:,:,0]
        pred=col(v[:,:,1:12])
        anchor=v[:,:,12:23]
        yp=col(v[:,:,23:34])
        out[key]=dict(focus=[stat((b*sign>0)[:,f]) for f in sectors.values()],
                    coefficient=r2(b[:,S],alpha[:,S]),sign=stat((b*alpha>0)[:,S]),
                    vector=stat(cosine(v[:,S,34:],truth[:,S])),
                    norm_R=r2(np.linalg.norm(v[:,S,34:],axis=2),np.linalg.norm(truth[:,S],axis=2)),
                    dose_corr=float(np.corrcoef(abs(b[:,S]).ravel(),abs(alpha[:,S]).ravel())[0,1]),
                    plus_zero=r2(pred[:,S],dx[:,S]),plus_mean=r2(pred[:,S]-mu,dx[:,S]-mu),
                    plus_ind=r2(indiv(pred[:,S]),indiv(dx[:,S])),
                    plus_norm=r2(np.linalg.norm(pred[:,S],axis=2),np.linalg.norm(dx[:,S],axis=2)),
                    plus_cos=stat(cosine(pred[:,S],dx[:,S])),
                    plus_margin=r2(margin(pred)[:,S]*valid[:,None],margin(dx)[:,S]*valid[:,None]),
                    natural_switch=r2(yp[:,S],col(z[:,swap]-z)[:,S]),
                    natural_ind=r2(indiv(yp[:,S]),indiv(col(z[:,swap]-z)[:,S])),
                    initial_winner=stat((anchor.argmax(2)==z.argmax(2))[:,S]),
                    shifted_winner=stat(((anchor+pred).argmax(2)==a["111"].argmax(2))[:,S]),
                    boundary_R=r2(risk(anchor)[:,S],risk(z)[:,S]),
                    boundary_change=r2((risk(anchor+pred)-risk(anchor))[:,S],(risk(a["111"])-risk(z))[:,S]))
        residuals[key]=(indiv(pred[:,S])-indiv(dx[:,S]))**2
    out['comparison']={k:stat(t-residuals['joint14'],den=indiv(dx[:,S])**2) for k,t in residuals.items()}
    out['focus_natural']=[stat((alpha*sign>0)[:,f]) for f in sectors.values()]
    out['clipped']=int((abs(p["joint14"][:,:,0])>2).sum())
    return out

def branches(z,a):
    delta=col(a['111']-z)[:,S]
    resid=col(a['000']-z)[:,S]
    Y=indiv(delta)
    shares={}
    def account(v):
        x=indiv(v)
        return dict(share=stat(x*Y,den=Y**2),common_and_indiv=stat(v*delta,den=delta**2),
                    perturb=stat(x**2,den=Y**2),signed=stat(margin(v)[:,::2],valid))
    shares['residual']=account(resid)
    added=resid.copy()
    for i,key in enumerate(['attn','gate','up']):
        part=np.zeros_like(delta)
        for bits in product((0,1),repeat=3):
            if bits[i]:continue
            flip=list(bits)
            flip[i]=1
            low,high=[''.join(map(str,v)) for v in (bits,flip)]
            part+=col(a[high]-a[low])[:,S]/(6 if sum(bits)==1 else 3)
        added+=part
        off=a[['011','101','110'][i]]
        shares[key]=dict(**account(part),ko=stat(indiv(col(a['111']-off)[:,S])**2,den=Y**2),
            changes=int((a['111'][:,S].argmax(2)!=off[:,S].argmax(2)).sum()),
            risk_ms=stat((risk(a['111'])[:,S]-risk(off)[:,S])**2))
    shares['closure']=float(abs(delta-added).max())
    assert shares['closure']<1e-10
    shares['gate_up_at_full_A']=account(col(a['111']-a['101']-a['110']+a['100'])[:,S])
    shares['nonlinear']=stat(indiv(col(a['111']+a['minus']-2*z)[:,S])**2,den=Y**2)
    return shares


def report(tag):
    d,z,anon,a,p,proj,h,vec=load(tag)
    site=np.load(d/'site.npz')
    mid=site['mid'].astype(float).reshape(40,160,8)
    spread=lambda v:v[:,:,1::2]-v[:,:,::2]
    raw=spread(proj)
    att=spread(mid-proj[:-1])
    mlp=spread(proj[1:]-mid)
    assert abs(np.diff(raw,axis=0)-att-mlp).max()<1e-6
    q=verify_controls(z,anon)
    out=dict(behavior=q,forecast=forecast(p,z,a,h,vec,tag),branches=branches(z,a),
          trace=raw.mean(1).tolist(),att=att.mean(1).tolist(),mlp=mlp.mean(1).tolist(),interventions={})
    loss=site['missing'].reshape(160,8)
    shift=loss[:,1::2]-loss[:,::2]
    for key,f in sectors.items():
        frames=slice(f.start//2,f.stop//2)
        goal=z[:,swap][:,f]
        natural=z[:,f]
        out[key]=dict(p28=stat(raw[28,:,frames]),earlier=stat(raw[24,:,frames]),
               attention=stat(att[24:28,:,frames].sum(0)),mlp=stat(mlp[24:28,:,frames].sum(0)),
               loss=stat(shift[:,frames]),aftercut=stat((raw[28]-shift)[:,frames]),
               baseline=int((natural.argmax(2)==gold[:,swap][:,f])[valid].sum()),
               flipped=int((goal.argmax(2)==gold[:,swap][:,f])[valid].sum()))
        arms={}
        for name,xx in a.items():
            v=xx[:,f]
            old=natural.argmax(2)==gold[:,f]
            good=v.argmax(2)==gold[:,f]
            arms[name]=dict(Dloss=stat(signal(natural)-signal(v),valid),
                        R=r2(col(v-natural),col(goal-natural)),
                        individual=r2(indiv(col(v-natural)),indiv(col(goal-natural))),
                        error=stat(col(v-natural)**2),
                        flips=int((v.argmax(2)==gold[:,swap][:,f])[valid].sum()),
                        wrong=int((old&~good)[valid].sum()),improved=int((~old&good)[valid].sum()),
                        same_damage=int((old&~good)[~valid].sum()),same_base=int(old[~valid].sum()))
        out['interventions'][key]=arms
    out['cut_rescue_vs_random']=stat((signal(a['partial'])-signal(a['sham']))[:,2:],valid)
    out['drop_vs_random']=stat((signal(a['drop_random'])-signal(a['drop']))[:,2:],valid)
    out['true_vs_old']=float(abs(a['common']-a['common_old']).max())
    out['example']={k:dict(m=margin(v)[1].tolist(),w=[colors[x] for x in v[1].argmax(1)],
          red=v[1,:,8].tolist(),green=v[1,:,4].tolist()) for k,v in dict(natural=z,**a).items()}
    out['case_proj']=proj[28,1].tolist()
    out['case_pred']=p['joint14'][1,:,0].tolist()
    with (B/f'{tag}_cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['i','name','j','gold','natural','anon','opposite_truth','early_alpha','actual_alpha','predicted_switch','oracle_switch','positive_d','cut','partial','common_ko',*colors])
        for i in ii:
            for j in range(8):
                writer.writerow([i,panel[i//2]['names'][i%2],j,colors[gold[i,j]],colors[z[i,j].argmax()],
                    colors[anon[i,j].argmax()],colors[gold[i,j^1]],p['joint14'][i,j,0],
                    proj[28,i,j^1]-proj[28,i,j],*[colors[a[k][i,j].argmax()] for k in ('predict','oracle','111','cut','partial','common')],*z[i,j]])
    write(B/f'{tag}_metrics.json',out)
    print(tag,[x['n'] for x in q.values()],out['true_vs_old'])


if __name__=="__main__":
    check_write(B,1<<26)
    old.verify(B/'seal.json')
    for tag in sys.argv[1:] or models:
        report(tag)

