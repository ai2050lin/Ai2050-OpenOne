"""Direct absolute A/B contrasts, paired post-hoc K conditional on V and specificity checks."""
from verify_p4512_specificity import *
def final():
    q=check12();checkjoint(q)
    plan=read(ID12/'offline_plan.json');d=ID12/'local';ix=read(d/'index.json')
    need(plan['spec']==specid() and plan['code']==file_sha(HERE/'verify_p4512_specificity.py') and
         ix['files']==src.inventory(d) and ix['plan']==digest(plan)==file_sha(ID12/'offline_plan.json'),'specificity')
    a=read(d/'conclusion.json')['panels']
    f=fam(q);z=np.load(JD/'scores.npz');units=np.load(JD/'units.npz');details={};checks=0
    for mode in ['native','tail32']:
        for space,y in [('ten',color(z[mode])),('unit9998',units[mode][...,3:].astype(float))]:
            for j,frame in enumerate(FRAMES):
                for p,part in enumerate(['flower','fruit']):
                    for k,order in enumerate(['first','last']):
                        fixed=2*(p^k)
                        key='_'.join([mode,frame,part,order,space])
                        def signal(i,s):
                            r=np.arange(85)[:,None]*8+np.arange(2)+680*j+4*k+2*s
                            return y[r,i,fixed+1-s]-y[r,i,fixed+s]
                        def treatment(i,s):return signal(i,s)-signal(1,s)
                        def pair(i):return np.stack([treatment(i,s) for s in range(2)],1)
                        t=pair(3);u=t[:,1]-t[:,0]
                        eq(ratio(norm(t[:,0]+t[:,1]),2*norm(t),f),a[key]['share'])
                        eq(1-norm(u[:,0]-u[:,1]).sum()/norm(u).sum(),a[key]['alias'][0])
                        for name in ['out5','PKV','raw5','card']:
                            b=pair(CONDITIONS.index(name))
                            eq(score0(u,b[:,1]-b[:,0]),a[key]['gap_'+name]['R'][0])
                            eq(score0(t.sum(1),b.sum(1)),a[key]['shared_'+name]['R'][0])
                        checks+=10
                        if space=='ten':
                            v=pair(CONDITIONS.index('PV'));kv=pair(CONDITIONS.index('PKV'))
                            details[key]=ratio(norm(t-v)-norm(t-kv),norm(t),f)
    # Paired top restoration on the exact same four donor arms per recipient.
    labels=[]
    for m in ['native','tail32']:
        raw=z[m][...,:11];labels.append(np.where((raw==raw.max(-1,keepdims=True)).sum(-1)==1,raw.argmax(-1),-1))
    top=np.where(labels[0]==labels[1],labels[0],-1)
    ok=(top[:,1]!=top[:,3])&(top[:,1]>=0)&(top[:,3]>=0)
    hit=lambda k:(top[:,CONDITIONS.index(k)]==top[:,3])&ok
    pv=hit('PV');pkv=hit('PKV')
    count=lambda a:a.reshape(2,85,-1).sum((0,2))
    topgain=ratio(count(pkv)-count(pv),count(ok),f)
    item=dict(phase=4512,scope=SCOPE12,receipt=None,audit=AUD,specificity=file_sha(d/'index.json'),script=file_sha(Path(__file__)),checks=checks,
       extra='Post hoc after top and specificity. Add part keys given part values, same intervention, family bootstrap. No tuning or new data.',
       part_key_gain=details,changed=int(ok.sum()),onlyPV=int((pv&~pkv).sum()),onlyPKV=int((pkv&~pv).sum()),gain=topgain)
    path=BASE12/'final.json'
    if not path.exists():save(path,item)
    need(read(path)==item,'final')
    print(parent.now(),checks,file_sha(path),topgain,item['onlyPV'],item['onlyPKV'])
if __name__=='__main__':final()
