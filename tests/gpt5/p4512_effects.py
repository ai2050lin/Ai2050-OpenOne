"""P4512 -- incremental causation and separate whole-part contrast."""
from p4512_base import *
EF12=BASE12/'effects'
def panels(d):
    u=np.load(d/'units.npz')
    for mode,pan in data07(d):
        for space,z in [('ten',pan['ten']),('eleven',pan['eleven']),('trio',u[mode][...,:3].astype(float)),
                        ('unit9998',u[mode][...,3:].astype(float))]:
            for j,frame in enumerate(FRAMES):
                y=z.reshape(2,85,2,4,32,4,-1)[j]
                for p,organ in enumerate(['flower','fruit']):
                    def extract(r):
                        i=(r^p)*2
                        return y[:,r,:,:,i+1]-y[:,r,:,:,i]
                    f,r=extract(0),extract(1)
                    for a,w in enumerate([f,r]):
                        tag='_'.join([mode,frame,organ,['first','last'][a],space])
                        yield tag,j,a,space,(r[:,:,0]-f[:,:,0]),w*(1-2*a)
def draw12(q):
    # Exact same 4000 family resamples as ratio(), collect multiplicities once.
    families,idx=np.unique(fam(q),return_inverse=True)
    m=len(families);ids=np.random.default_rng(4475).integers(m,size=(4000,m))
    w=np.zeros((4000,m));np.add.at(w,(np.arange(4000)[:,None],ids),1)
    return np.vstack([np.ones(85),w[:,idx]])
def fit12(draw,t,x,c):
    den=norm(t);err=norm(t-x);u=norm(t-c)
    full=draw@np.stack([den,den-err,den-u,u-err,(norm(t)+norm(x)-err)/2],1)
    stats=full[:,1:]/np.maximum(full[:,:1],1.e-15)
    r=dict(zip(['R','simple','gain','signed'],np.vstack([stats[0],np.quantile(stats[1:],[.025,.975],axis=0)]).T.tolist()))
    eq(score0(t,x),r['R'][0])
    return r
def trial12(draw,t,x,c,ok=True):
    v=fit12(draw,t,x,c)
    v['passed']=bool(ok and v['signed'][1]>.5 and v['R'][0]>.5 and v['gain'][0]>=.1 and v['gain'][1]>0)
    return v
def simple12(key,l,name,v):
    return dict(panel=key,layer=l,test=name,R=v['R'][0],lower=v['R'][1],ctrl=v['simple'][0],signed=v['signed'][0],
                signedLower=v['signed'][1],gain=v['gain'][0],lowGain=v['gain'][1],passed=v['passed'])
def assess(q,log):
    draw=draw12(q);rows=[];cases=[];report={};ds={};dose={}
    for l in [25,26]:
        dose[l]=np.load(D12/f'b{l}.npz')['dose'].reshape(2,85,2,4,6).astype(float)
    for h,(key,j,a,space,whole,w) in enumerate(panels(D12)):
        for l in [25,26]:
            base=l-24;off=4+(l-25)*14;key0=key+'_'+str(l);reg=report[key0]={}
            raw=dose[l][j,:,a]
            rms=np.sqrt((raw**2).mean((0,1)));ratios=rms[1::2]/rms[::2]
            ds[key0]=dict(rms=rms.tolist(),ratio=ratios.tolist(),positive=(raw>0).mean((0,1)).tolist())
            t=w[:,:,base+1]-w[:,:,base]
            P={name:w[:,:,off+i]-w[:,:,base] for i,name in enumerate(VAR)}
            def run(tag,x,c,target=t,ok=True):
                v=trial12(draw,target,x,c,ok);reg[tag]=v
                rows.append(simple12(key,l,tag,v))
            for x,c in [('V','K'),('PV','SV'),('PKV','SKV'),('A','M')]:
                run(x,P[x],P[c]);run(c,P[c],P[x]);run(x+'+'+c,P[x]+P[c],0*t)
            for i,(x,c) in enumerate([('A','turnA'),('M','turnM'),('G36','turn36')]):
                run(x+'_roll',P[x],P[c],P['PV'] if i==2 else t,.95<=ratios[i]<=1.05)
                if i<2:
                    reg[x]['passed'] &= reg[x+'_roll']['passed']
                    next(r for r in reversed(rows) if r['test']==x)['passed']=reg[x]['passed']
            run('G36',P['G36'],P['others'],P['PV'],reg['G36_roll']['passed'])
            run('others',P['others'],P['G36'],P['PV'])
            run('H32',P['H32'],P['G36'],P['PV'])
            run('G36_full',P['G36'],P['others']);run('H32_full',P['H32'],P['G36'])
            run('allParts',w[:,:,base+1]-w[:,:,0],w[:,:,base]-w[:,:,0],whole)
            run('twoBlocks',w[:,:,3]-w[:,:,1],t,whole)
            run('step',t,w[:,:,3]-w[:,:,1]-t,w[:,:,3]-w[:,:,1])
            if space=='ten':
                errors={k:norm(t-pred) for k,pred in P.items()}
                for ix,fam0 in enumerate(fam(q)):
                    cases.append(dict(case=key0+'_'+str(ix),family=fam0,den=norm(t)[ix],whole=norm(whole)[ix],
                        **{k:v[ix] for k,v in errors.items()}))
        if h%8==7:log(key,h+1,64)
    return dict(panels=report,doses=ds,source=file_sha(D12/'index.json')),cases,rows
if __name__=='__main__':stage12(EF12,assess,'Follow field plan. Compare V+K, PV+SV, PKV+SKV and A+M output approximations to zero, twoBlock contrast to whole and each step against both blocks separately. Descriptive auxiliaries only.')
