"""Frozen follow-up reductions, including terminal control and cross-stage anchors."""
from verify_p4511_basis import *
def measure_b(q,log):
    check_run(q)
    dose=np.load(BD/'units.npz')['dose'].reshape(2,85,2,4,6).astype(float)
    rows=[];cases=[];report={};ds={}
    def data(path):
        u=np.load(path/'units.npz')
        return {m:dict(ten=z['ten'],trio=u[m][...,:3].astype(float),white=u[m][...,3:].astype(float)) for m,z in data07(path)}
    old=data(T11);new=data(BD)
    for h,(mode,vals) in enumerate(new.items()):
        for j,fr in enumerate(FRAMES):
            for p,organ in enumerate(['flower','fruit']):
                for a,way in enumerate(['first','last']):
                    tag='_'.join([mode,fr,organ,way])
                    m=dose[j,:,a]
                    rms=np.sqrt((m*m).mean((0,1)))
                    support=float((m[...,4:]>0).all(2).mean())
                    ok=bool(.95<=rms[4]/rms[5]<=1.05 and support>=.99)
                    ds[tag]=dict(rms=rms.tolist(),ratio=float(rms[4]/rms[5]),support=support,passed=ok)
                    for space,z in vals.items():
                        def view(x,r):
                            a0=4*np.arange(8)+2*(p^r)
                            i=j*680+np.arange(85)[:,None]*8+r*4+np.arange(4)
                            return x[i][:,:,a0+1]-x[i][:,:,a0]
                        def change(x):
                            y=view(x,a)
                            return (y-y[:,:,:1])*(1-2*a)
                        y=change(z);v=change(old[mode][space])
                        total=view(z,1)[:,:,0]-view(z,0)[:,:,0]
                        label=tag+'_'+space;r=report[label]={}
                        def add(key,t,u,c):
                            s=fit01(q,t,u,c);eq(score0(t,u),s['R'][0]);eq(score0(t,c),s['simple'][0])
                            limit=.10 if key.endswith('_rest') else .05
                            s['qualified']=bool(ok and s['R'][0]>.5 and s['signed'][1]>.5 and s['gain'][0]>=limit and s['gain'][1]>0)
                            r[key]=s
                            rows.append(dict(panel=label,test=key,R=s['R'][0],ctrl=s['simple'][0],signed=s['signed'][0],
                                signedLow=s['signed'][1],gain=s['gain'][0],gainLow=s['gain'][1],qualified=s['qualified']))
                        for prefix,t in [('terminal',v[:,:,3]),('total',total)]:
                            for k,c in [('rest',y[:,:,5]),('single',v[:,:,4]),('roll',y[:,:,6]),('profile',y[:,:,7])]:
                                add(prefix+'_'+k,t,y[:,:,4],c)
                        earlier=v[:,:,2]
                        for n,x in [(24,y[:,:,1]),(25,y[:,:,2]),(26,y[:,:,3]),(27,v[:,:,3])]:
                            add('state'+str(n),total,x,earlier);earlier=x
                        if space=='ten':
                            den=norm(v[:,:,3]);err=norm(v[:,:,3]-y[:,:,4])
                            for ix,h0 in enumerate(fam(q)):
                                cases.append(dict(case=label+'_'+str(ix),family=h0,den=den[ix],error=err[ix]))
            log(mode+' '+fr,h*2+j+1,4)
    return dict(panels=report,doses=ds,source=file_sha(BD/'index.json')),cases,rows
if __name__=='__main__':stage11(BS,measure_b,dict(parent=digest(specb()),order='same as terminal, first and last. Main gate requires all three comparisons single, roll and rest with the thresholds in basis. Profile-only and full effect descriptive.'))
