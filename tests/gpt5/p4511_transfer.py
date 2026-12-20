"""Do pre-head states mediate the causal change in a fixed donor contrast?"""
from p4511_terminal import *
from p4511_effects import norm
RR=BASE11/'transfer'
def assess(q,log):
    check_t()
    u=np.load(T11/'units.npz')
    rows=[];cases=[];report={};ds={}
    for h,(mode,pan) in enumerate(data07(T11)):
        for j,frame in enumerate(FRAMES):
            for p,organ in enumerate(['flower','fruit']):
                for a,order in enumerate(['first','last']):
                    key='_'.join([mode,frame,organ,order])
                    dose=u['dose'].reshape(2,85,2,4,5)[j,:,a].astype(float)
                    rms=np.sqrt((dose*dose).mean((0,1)))
                    ratios=rms[[0,1]]/rms[[4,3]]
                    support=(dose[:,:,[0,1,3,4]]>0).all(2).mean()
                    ds[key]=dict(rms=rms.tolist(),ratios=ratios.tolist(),support=float(support),
                      passed=bool(ratios.min()>=.95 and ratios.max()<=1.05 and support>=.99))
                    for space,z in [('ten',pan['ten']),('eleven',pan['eleven']),('trio',u[mode][...,:3].astype(float)),
                                    ('unit9998',u[mode][...,3:].astype(float))]:
                        y=z.reshape(2,85,2,4,8,2,2,-1)[j]
                        # Absolute donor part p stays fixed. Species contrast is peer minus own for each recipient.
                        def arms(part):
                            v=y[:,part,:,:,p^part]
                            return v[:,:,:,1]-v[:,:,:,0]
                        f,r=arms(0),arms(1)
                        target=r[:,:,0]-f[:,:,0]
                        effect=(f-f[:,:,:1]) if not a else (r[:,:,:1]-r)
                        other=(r-r[:,:,:1])*(-1) if not a else f-f[:,:,:1]
                        label=key+'_'+space
                        reg=report[label]={}
                        def trial(tag,t,pred,c,matched=False):
                            v=fit01(q,t,pred,c);eq(score0(t,pred),v['R'][0])
                            v['passed']=bool(v['signed'][1]>.5 and v['R'][0]>.5 and v['gain'][0]>=.1 and v['gain'][1]>0
                                              and (not matched or ds[key]['passed']))
                            reg[tag]=v
                            rows.append(dict(panel=label,test=tag,R=v['R'][0],lower=v['R'][1],ctrl=v['simple'][0],signed=v['signed'][0],
                                signedLower=v['signed'][1],gain=v['gain'][0],lowGain=v['gain'][1],passed=v['passed']))
                        for i,l in enumerate([19,23,27],1):
                            w=effect[:,:,i];comp=target-other[:,:,i]
                            trial('E'+str(l),target,w,comp)
                            trial('other'+str(l),target,comp,w)
                        trial('E27roll',target,effect[:,:,3],effect[:,:,7],True)
                        for name,t in [('full',target),('E27',effect[:,:,3])]:
                            trial(name+'_scalar',t,effect[:,:,4],effect[:,:,5])
                            trial(name+'_roll',t,effect[:,:,4],effect[:,:,6],True)
                            trial(name+'_remainder',t,effect[:,:,5],effect[:,:,4])
                            trial(name+'_sum',t,effect[:,:,4]+effect[:,:,5],0*t)
                        if space=='ten':
                            errors={k:norm(target-effect[:,:,j0]) for j0,k in enumerate(GROUPS)}
                            for ix,fam0 in enumerate(fam(q)):
                                cases.append(dict(case=key+'_'+str(ix),family=fam0,den=norm(target)[ix],
                                    **{k:v[ix] for k,v in errors.items()}))
            log(mode+' '+frame,h*2+j+1,4)
    for mode in ['native','tail32']:
        for frame in FRAMES:
            for organ in ['flower','fruit']:
                root=mode+'_'+frame+'_'+organ
                for l in ['19','23','27']:
                    a0=report[root+'_first_ten']['E'+l]
                    b0=report[root+'_last_ten']['other'+l]
                    eq(a0['signed'][0]+b0['signed'][0],1.)
    return dict(panels=report,doses=ds,source=file_sha(T11/'index.json')),cases,rows
if __name__=='__main__':stage11(RR,assess,'Use terminal rules, two orderings of direct terminal change and complementary prefix. Keep donor species, name and organ fixed. Use matched dose only where calibrated.')
