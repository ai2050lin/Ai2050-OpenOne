"""P4503 readback and different-formula cross-checks on the same machine."""
from p4503_base import *
import p4503_interaction as inter,p4503_select as sel,p4503_split as sp,p4503_positions as stopped
import p4503_groups as groups,p4503_bridge as br
from p4496_verify import restore,eq,color,score0
from p4502_verify import contrasts,check_fit
def cancelled():
    plan=read(stopped.ROOT/'plan.json');pf=read(stopped.PF)
    need(digest(plan)==digest(stopped.design()[0])==pf['plan_sha256'] and not stopped.D.exists(),'cancel before allocation')
    need(not any(set(x['reasons'])&{'same_analysis_key','same_acquisition_key'} for x in pf['matches']),'dup')
    return dict(state='cancelled_before_local_capture',plan=pf['plan_sha256'],preflight=pf['preflight_id'],
      receipt=file_sha(stopped.PF),matches=len(pf['matches']),historical=len(pf['historical_matches']))
def before():
    r=read(inter.D/'conclusion.json');tab=lines(inter.D);n=0
    for key,z in r.items():
        if key=='positions':continue
        rows=[x for x in tab if x['case'].rsplit('_',1)[0]==key]
        need(len(rows)==85,'genera')
        for k,a in [('single','identity'),('scalar','scaled'),('alias','alias'),('frame','frame')]:
            eq(1.-sum(x[k]**2 for x in rows)/sum(x['zero']**2 for x in rows),z[a]['R'][0]);n+=1
    return n

@threadpool_limits.wrap(limits=4)
def selection():
    x=f64(np.load(sel.D/'heads.npy'));w=f64(np.load(sel.D/'output.npy'))
    a=x[:,1]-x[:,0];r=read(sel.D/'conclusion.json')
    for count,key in [(8,'groups'),(40,'queries')]:
        arr=[]
        for p,z in zip(np.split(a,count,1),np.split(w,count,1)):
            gram=z.T@z
            arr.append(float(((p@gram)*p).sum()))
        eq(arr,r[key])
    return 48
def panels(mod):
    z=np.load(mod.D/'scores.npz')
    for mode in ['native','tail32']:
        for key,fn in [('ten',color),('eleven',center)]:
            a,b=np.split(fn(z[mode]),2,axis=1)
            for j,fr in enumerate(FRAMES):
                for tag,y in contrasts(a-b,j).items():
                    if tag!='single':yield '_'.join([mode,key,fr,tag]),y
def split():
    r=read(sp.D/'conclusion.json');n=0
    for block,y in panels(sp):
        u=y[...,:8,:];v=y[...,8:,:]
        for bg,x in [('alone',u),('last',v),('interaction',v-u)]:
            t=r[block+'_'+bg]
            for k,i in enumerate(sp.LABELS[2:],2):
                j=[1,1,2,2,3,3][k-2]
                check_fit(x[...,j,:]-x[...,0,:],x[...,k,:]-x[...,0,:],t[i]);n+=2
    return n

def groupscheck():
    n=0;r=read(groups.D/'conclusion.json')
    for k,y in panels(groups):
        t=y[...,1,:]-y[...,2,:]
        dif=y[...,1:2,:]-y
        z={name:dif[...,i,:] for i,name in enumerate(groups.NAMES) if i>=3}
        for v in ['withoutTop','withoutQ','withoutPair']:z['last_'+v]=t-z[v]
        z['sum']=dif[...,3:11,:].sum(-2)
        for name,p in z.items():check_fit(t,p,r[k][name]);n+=2
        check_fit(z['pair'],z['g6']+z['g3'],r[k]['pairSum']);n+=2
    return n
def bridgecheck():
    n=0;r=read(br.D/'conclusion.json')
    for k,y in panels(br):
        t=y[...,2,:]-y[...,3,:];a=y[...,0,:]-y[...,1,:]
        d=y[...,2,:]-y[...,4,:];e=y[...,0,:]-y[...,5,:]
        for name,p in [('interaction',d-e),('sameSolo',d-a),('sameLate',t-e)]:
            check_fit(t-a,p,r[k][name]);n+=2
        check_fit(a,e,r[k]['soloByLate']);n+=2
        for i,name in enumerate(br.NAMES):
            if i>=4 and i!=5:check_fit(t,y[...,2,:]-y[...,i,:],r[k][name]);n+=2
    return n
def matchcheck():
    import p4503_address as ad
    m=np.load(ad.D/'cosine.npz');r=read(ad.D/'conclusion.json')
    n=0
    for k,x in m.items():
        diag=np.diagonal(x,axis1=1,axis2=2)
        mutual=((x>=diag[:,:,None]-1e-12).sum(-1)==1)&((x>=diag[:,None,:]-1e-12).sum(1)==1)
        full=mutual.reshape(2,85,2).all((0,2))
        h=np.arange(170)
        ok=(diag>x[:,h,h^1]+1e-12)&(diag>x[:,h^1,h]+1e-12)
        eq([int(full.sum()),int(ok.reshape(2,85,2).all((0,2)).sum())],[r[k]['full'],r[k]['strict']]);n+=2
    return n

def partners():
    import p4503_partners as pa
    r=read(pa.D/'conclusion.json');n=0
    for k,v in panels(pa):
        d=v[...,::4,:]
        for j,name in enumerate(['V','cue','cuePair'],1):
            gap=d-v[...,j::4,:]
            t=gap[...,3,:]-gap[...,0,:]
            b=gap[...,1,:]-gap[...,2,:]
            for l,p in [('early',(t+b)*.5),('late',(t-b)*.5)]:
                check_fit(t,p,r[k][name+'_'+l]);n+=2
        check_fit(v[...,12,:]-v[...,13,:],v[...,12,:]-v[...,15,:],r[k]['both']);n+=2
    return n
def impact():
    import p4503_impact as im
    rows=lines(im.D);r=read(im.D/'conclusion.json');n=0
    for block,val in r.items():
        a=[v for v in rows if v['case'].startswith(block+'_')]
        need(len(a)==1360,'impact layout')
        for key,x in val.items():
            fail=[v[key]!=v['V'] for v in a]
            affected={i%680//8 for i,w in enumerate(fail) if w}
            stable={i%680//8 for i,w in enumerate(fail) if w and a[i]['stable']}
            eq([sum(fail),len(affected),len(stable)],[x['bad'],x['affected'],x['stableAffected']]);n+=3
    return n

def main():
    import p4503_partners as pa,p4503_address as ad,p4503_impact as im
    wide.disk(BASE);print(parent.now(),'start',flush=True)
    prior03();pre=cancelled();z={}
    for mod in [inter,sel,sp,groups,ad,br,pa,im]:
        z[mod.ROOT.name]=restore(mod)
    for mod,parents in [(sp,[inter]),(groups,[sp,sel]),(ad,[sp,sel]),(br,[sp,sel]),(pa,[groups,sp]),(im,[pa,br])]:
        for p0,sha in zip(parents,[mod.PAR,getattr(mod,'SUB',None)]):
            v=z[p0.ROOT.name]
            need(v['index']==sha and v['end']<=z[mod.ROOT.name]['start'],'dependency')
    for a,b in zip(['select','split','groups','bridge'],['split','groups','bridge','partners']):
        need(z[a]['end']<=z[b]['start'],'serial')
    print(parent.now(),'independent reductions',flush=True)
    counts=dict(early=before(),selection=selection(),split=split(),groups=groupscheck(),address=matchcheck(),
              bridge=bridgecheck(),partners=partners(),impact=impact())
    out=dict(script=file_sha(HERE/'p4503_verify.py'),previous=REF03,stages=z,counts=counts,positions=pre,
             bytes=sum(x['bytes'] for x in z.values()),scope='same host exposed analysis only, no upload or registration')
    target=BASE/'audit.json'
    if not target.exists():save(target,out)
    need(read(target)==out,'audit')
    print(parent.now(),counts,out['bytes'],file_sha(target))
if __name__=='__main__':main()
