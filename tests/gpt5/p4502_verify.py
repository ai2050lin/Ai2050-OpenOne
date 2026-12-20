"""P4502. Same machine, direct evidence and independent reductions. No new capture."""
from p4502_base import *
import p4502_routes as rt,p4502_channel as ch,p4502_transfer as tr,p4502_block as priorblock
import p4502_warning as wn,p4502_stability as st
from p4496_verify import eq,score0,color,restore
from p4494_verify import bad
def failures():
    p=read(priorblock.PF);plan=read(priorblock.ROOT/'plan.json')
    need(not priorblock.D.exists() and digest(priorblock.design()[0])==digest(plan)==p['plan_sha256'],'not started')
    a=bad(rt,ch.PAR,'index 2 is out of bounds for axis 1')
    need('done 41/41' in (rt.D/'output.log').read_text(encoding='utf8') and
         read(rt.D/'runtime.json')['receipt']==a['receipt'],'completed GPU capture')
    draft=rt.ROOT/'draft_before_json_normalization.json'
    need(file_sha(draft)=='8e087f960ff027579394ca92717322087d563c28d316e7c2cd08543caf56ea48','draft')
    return a,dict(plan=p['plan_sha256'],receipt=file_sha(priorblock.PF),preflight=p['preflight_id'],
          state='replaced_before_launch',matches=len(p['matches']),historical=len(p['historical_matches']))
def firsts():
    rep=read(st.D/'conclusion.json');r=read(wn.D/'conclusion.json');n=0
    z=np.load(mix.D/'scores.npz')
    for i,k in [('own','truePart'),('res23','predPart')]:
        a,b=[np.argmax(z[mode][:,[mix.idx(i),mix.idx(k)],:11],axis=2) for mode in ['native','tail32']]
        x=a[:,0]!=a[:,1];y=b[:,0]!=b[:,1]
        v=rep[i]['all']
        eq([x.sum(),y.sum(),(x&y).sum(),(x&(a==b).all(1)).sum()],[v[t] for t in ['native','tail32','shared','samePair']]);n+=4
        for j,f in enumerate(FRAMES):
            g=slice(680*j,680*(j+1))
            for mode,w in [('native',x),('tail32',y)]:
                items=[z0 for z0 in lines(wn.D) if z0['case'].startswith(mode+'_'+i+'_')][g]
                flags=np.array([u['desired_full']!=u['anchor'] for u in items])
                t=r[mode+'_'+i+'_'+f]['hits']['desired_full']
                eq([(flags&w[g]).sum(),flags.sum(),w[g].sum()],[t['hit'],t['flagged'],t['n']]);n+=3
    return n
def contrasts(a,j):
    # Genus, plant part, species, name form, arm, color.
    v=a[680*j:680*(j+1)].reshape(85,2,2,2,*a.shape[1:])
    d=v[:,0]-v[:,1]
    return dict(single=v,part=d,double=d[:,0]-d[:,1])
def check_fit(t,y,w):
    eq([score0(t,y),float((t*y).sum()/(t*t).sum())],[w['R'][0],w['signed'][0]])
def channel(early=False):
    import p4502_windows as w
    r=read((w.D if early else ch.D)/'conclusion.json');n=0
    z=dict(np.load((w.D if early else rt.D)/'scores.npz'));z['unit']=f64(np.load((w.D if early else rt.D)/'unit.npy'))[:,:,None]
    for mode,x in z.items():
        vals={'z':x} if mode=='unit' else dict(ten=color(x),eleven=center(x))
        for label,u in vals.items():
            for h,a in [(8,'truePart'),(16,'predPart')]:
                for j,f in enumerate(FRAMES):
                    for tag,d in contrasts(u[:,:8]-u[:,h:h+8],j).items():
                        if tag=='single':continue
                        if early:
                            # Remove the even part; complement all three bits at once.
                            d=(d-d[...,::-1,:])/2
                        target=d[...,0,:];key='_'.join([mode,a,label,f,tag]);t=r[key]
                        v={}
                        for k,cols in [('entry',[0,2,4,6]),('prefix',[0,1,4,5]),('pins',[0,1,2,3])]:
                            v[k]=d[...,cols,:].mean(-2)
                        v['joint']=target-sum(v.values())
                        for k,y in zip(w.LABELS if early else v,v.values()):check_fit(target,y,t[k]);n+=2
    return n

def transfer():
    r=read(tr.D/'conclusion.json');n=0
    for mode,x in np.load(tr.D/'scores.npz').items():
        for j,fr in enumerate(FRAMES):
            for label,z in [('ten',color(x)),('eleven',center(x))]:
                for tag,d in contrasts(z,j).items():
                    for l,p in enumerate(['total','gap']):
                        t=d[...,l,:]-d[...,2,:]
                        for side in range(2):
                            key='_'.join([mode,p,fr,str(side),label,tag])
                            for k,offset in [('whole',0),('unit',4),('rest',8)]:
                                y=d[...,4+l*10+offset+side,:]
                                pred=(y-d[...,2,:]) if side else (d[...,l,:]-y)
                                check_fit(t,pred,r[key][k]);n+=2
        top=x[:,:,:11].argmax(-1)
        for i,p in enumerate(['total','gap']):
            for j,k in enumerate(['whole','roll','unit','rollunit','rest']):
                l=4+i*10+j*2
                both=(top[:,l]==top[:,2])&(top[:,l+1]==top[:,i])&(top[:,i]!=top[:,2])
                eq(both.sum(),r['winners'][mode][p][k+'both']);n+=1
    return n

def whites():
    import p4502_white as w
    r=read(w.D/'conclusion.json');n=0
    for mode,raw in np.load(tr.D/'scores.npz').items():
        x=raw[:,:,:11].astype(float)
        for j,fr in enumerate(FRAMES):
            for tag,d in contrasts(x,j).items():
                if tag=='single':continue
                for p,label in enumerate(['total','gap']):
                    for s in [0,1]:
                        ref=r['_'.join([mode,label,fr,str(s),tag])]
                        for i,k in enumerate(['whole','roll','unit','rollunit','rest']):
                            z=d[...,p if s==0 else 2,:]-d[...,4+10*p+2*i+s,:]
                            full=z-z.mean(-1,keepdims=True)
                            fraction=1.-np.sum(color(z)**2)/np.sum(full*full)
                            eq(fraction,ref['share'][k][0]);n+=1
    return n
def main():
    import p4502_white as w,p4502_windows as win
    wide.disk(BASE);print(parent.now(),'start',flush=True)
    prior02()
    failed,notrun=failures()
    results={'routes':failed}
    for mod in [wn,st,ch,tr,w,win]:results[mod.ROOT.name]=restore(mod)
    for mod,parents in [(rt,[wn]),(st,[wn]),(ch,[rt]),(tr,[wn]),(w,[tr,st]),(win,[ch])]:
        for srcmod,sha in zip(parents,[mod.PAR,getattr(mod,'SUB',None)]):
            a=results[srcmod.ROOT.name]
            need(a['index']==sha and a['end']<=results[mod.ROOT.name]['start'],'dependency '+mod.ROOT.name)
    for a,b in [('routes','transfer'),('transfer','windows')]:
        need(results[a]['end']<=results[b]['start'],'serial')
    print(parent.now(),'independent reductions',flush=True)
    counts=dict(winners=firsts(),receiver=channel(),windows=channel(True),transfer=transfer(),white=whites())
    out=dict(script=file_sha(HERE/'p4502_verify.py'),stages=results,counts=counts,previous=REF02,
        bytes=sum(a['bytes'] for a in results.values()),block=notrun,scope='same host, no registration or upload')
    target=BASE/'audit.json'
    if not target.exists():save(target,out)
    need(read(target)==out,'audit')
    print(parent.now(),counts,out['bytes'],file_sha(target))
if __name__=='__main__':main()
