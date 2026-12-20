"""Predeclared contrasts. No target retrieval from edited activations."""
from p4510_field import *
from p4496_verify import eq,score0
SC=BASE10/'scores';SD=SC/'local'
def top10(q):
    raw=np.load(D10/'scores.npz');names=q['design']['colors']
    m=['native','tail32']
    z=np.stack([raw[k][:,:,:11].argmax(-1) for k in m])
    same=(z[0,:,:2]==z[1,:,:2]).all(-1)
    changes=same&(z[0,:,0]!=z[0,:,1]);same_top=same&~changes
    flower=np.arange(N)%8<4
    ok=jt.rowsets(q)[np.arange(N)%680//8]&flower
    need(ok.sum()==168,'reference subset')
    report=dict(events=int(changes.sum()),flower=int((changes&flower).sum()),stable=int((changes&ok).sum()),
        agree=int(same.sum()),same=int(same_top.sum()),effects={})
    for k in range(2,32,2):
        copy=(z[:,:,k]==z[:,:,1]).all(0);restore=(z[:,:,k+1]==z[:,:,0]).all(0)
        both=copy&restore&changes
        report['effects'][ARMS[k][:-5]]=dict(copy=int((copy&changes).sum()),restore=int((restore&changes).sum()),both=int(both.sum()),
            flower=int((both&flower).sum()),stable=int((both&ok).sum()),extraBoth=int(((~copy|~restore)&same_top).sum()),
            stableTop=[int((ok&(v[:,k]!=v[:,0])).sum()) for v in z],
            stableRestore=[int((ok&(v[:,k+1]!=v[:,1])).sum()) for v in z],
            newStable=int((ok&same_top&(~copy|~restore)).sum()))
    rows=[]
    for i,r in enumerate(testrows(q)):
        color=r['gold']
        rows.append(dict(case=r['case_id'],noun=r['noun'],stable=bool(ok[i]),event=bool(changes[i]),
            reference='' if color is None else names[color],
            **{mode+str(j):names[int(z[h,i,j])] for h,mode in enumerate(m) for j in range(32)}))
    return report,rows
def effects(q,log):
    data=np.load(D10/'detail.npz');fc=np.load(D10/'forecast.npz')
    t0,tab=top10(q)
    result={};rows=[]
    for h,(mode,panel0) in enumerate(data07(D10)):
        panel=dict(ten=panel0['ten'],eleven=panel0['eleven'],**{k:data[mode+'_'+k].astype(float) for k in ('gate','up','product')})
        dose=np.stack([data[mode+'_dose'+str(k)].astype(float) for k in (31,32,33,34)],2)
        for j,fr in enumerate(FRAMES):
            v=one99(dose,j).mean(0);early=np.sqrt(v[:,:3].sum(1));late=np.sqrt(v[:,3])
            for kind in ('single','double'):
                def view(y):return segment(y,j,kind)
                for a,way in enumerate(('copy','restore')):
                    tag='_'.join([mode,fr,kind,way]);r=result[tag]={}
                    def add(name,t,y,c,ratio=1.,gate='report'):
                        s=fit01(q,t,y,c)
                        eq(score0(t,y),s['R'][0]);eq(score0(t,c),s['simple'][0])
                        ok=s['R'][0]>.1 and s['gain'][0]>=.05 and s['gain'][1]>0
                        if gate=='matched':ok=ok and .95<=ratio<=1.05
                        if gate=='forecast':ok=s['R'][0]>.5 and s['R'][1]>0
                        if gate=='report':ok=False
                        s.update(dose=float(ratio),rule=gate,passed=bool(ok),strong=bool(ok and s['R'][0]>.5 and s['signed'][1]>.5))
                        r[name]=s
                        rows.append(dict(panel=tag,test=name,R=s['R'][0],lo=s['R'][1],hi=s['R'][2],signed=s['signed'][0],
                            ctrl=s['simple'][0],gain=s['gain'][0],lower=s['gain'][1],dose=ratio,rule=gate,passed=s['passed'],strong=s['strong']))
                    for space,z in panel.items():
                        x=[view(z[:,i]) for i in range(32)]
                        def eff(i):return x[i+a]-x[a]
                        k0=space+'_';full=eff(2);target=x[1-a]-x[a]
                        add(k0+'all_T',target,full,0*target)
                        for i in [4,6,8,10,12,14,16,18,20]:
                            add(k0+ARMS[i][:-5]+'_all',full,eff(i),0*target,early[i+a]/early[2+a])
                        for i,ctrl in zip([10,12,14],['norm','random','roll']):
                            add(k0+'k128_'+ctrl,full,eff(4),eff(i),early[4+a]/early[i+a],
                                  'matched' if i==14 else 'count')
                        if space in ['ten','eleven']:
                            add(k0+'up_gate',eff(22),eff(24),eff(26),late[24+a]/late[26+a],'factor')
                            add(k0+'gate_trio',eff(22),eff(26),0*target)
                            add(k0+'sum_trio',eff(22),eff(24)+eff(26),0*target)
                            for i,k in [(28,'up'),(30,'gate')]:
                                add(k0+'hold_'+k,full,eff(i),0*target)
                                add(k0+'through_'+k,full,full-eff(i),0*target)
                            add(k0+'trio_T',target,eff(22),0*target)
                        elif mode=='native':
                            estimates=fc[space]
                            for h0,i in enumerate(fc['arms']):
                                add('forecast_'+space+'_'+ARMS[i][:-5],eff(i),view(estimates[:,h0,a]),0*target,gate='forecast')
            log(mode+' '+fr,2*h+j+1,4)
    return dict(effects=result,top=t0),tab,rows
def run_stage(root,calc):
    p=argparse.ArgumentParser();p.add_argument('action',choices=['local','verify']);first=p.parse_args().action=='local'
    plan,q=preflight();verify10(plan)
    for m in STAGES:check07(m,read(OUT/'complete.json')['stages'][m.ROOT.name])
    d=root/'local'
    local=dict(scope=SCOPE10,receipt=None,plan=digest(plan),source=file_sha(D10/'index.json'),
        scorer=file_sha(Path(__file__)),entry=file_sha(Path(calc.__code__.co_filename)))
    if first:
        root.mkdir(exist_ok=True);b.host.freeze(root/'offline_plan.json',local);d.mkdir()
    need(local==read(root/'offline_plan.json'),'plan')
    start=parent.now();log=cpu_log(d) if first else lambda *args:None
    with threadpool_limits(limits=3):
        a,rows,tab=calc(q,log)
        b.host.write(d,a,rows,tab,first=first)
    if first:save(d/'index.json',dict(start=start,end=parent.now(),state='completed',plan=digest(local),files=src.inventory(d)))
    ix=read(d/'index.json');need(ix['files']==src.inventory(d) and ix['plan']==digest(local),'index')
    print(parent.now(),len(rows),len(tab),file_sha(d/'index.json'))
if __name__=='__main__':run_stage(SC,effects)
