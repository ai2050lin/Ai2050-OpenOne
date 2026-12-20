"""P4494 same-node inventory, exact score replay and independent reductions."""
from p4494_base import *
import p4494_contrast as con,p4494_reverse as rev,p4494_pool as pool,p4494_contest as contest
import p4473_verify as audit,p4494_route as route,p4494_orientation as orient
def bad(mod,sha,msg):
    pf=read(mod.PF);plan=read(mod.ROOT/'plan.json')
    ix=read(mod.D/'index.json')
    need(ix['state']=='failed' and msg in ix['error'] and file_sha(mod.D/'index.json')==sha,'failure')
    need(ix['files']==src.inventory(mod.D) and digest(mod.design()[0])==digest(plan)==pf['plan_sha256'],'source')
    need(not any(set(x['reasons'])&{'same_analysis_key','same_acquisition_key'} for x in pf['matches']),'duplicate')
    return dict(state='failed',index=sha,receipt=file_sha(mod.PF),preflight=pf['preflight_id'],plan=pf['plan_sha256'],
       start=ix['start'],end=ix['end'],matches=len(pf['matches']),historical=len(pf['historical_matches']),
       bytes=sum(x.stat().st_size for x in mod.ROOT.rglob('*') if x.is_file()))
def equal(x,y):need(np.allclose(x,y,atol=1e-8,rtol=1e-6),'formula')
def axes(x):
    z=x[...,[0,1,2,3,4,5,6,7,8,10]].astype(float)
    return z-z.sum(-1,keepdims=True)/10
def dist2(x):return (x*x).sum(-1)
def costs(x):return dist2(x[:,1:]-x[:,0:1])
def difference(x):return costs(x)[:,1]-costs(x)[:,0]
def compare0(x,y):
    a=np.sign(x);b0=np.sign(y)
    return np.where((abs(x)<1e-12)|(abs(y)<1e-12),.5,(a==b0)*1.)
def eqR(x,y):return 1-np.sum((x-y)**2)/np.sum(x**2)
def checkmat(q):
    v=np.load(rev.D/'full.npy').astype(float)[DEV:]
    d=np.concatenate([actual(l,q)[DEV:] for l in HEAD],1)
    df=np.arange(N)
    def matched(i):
        pieces=[]
        for x in np.split(d,2,1):
            n=np.linalg.norm(x,axis=1)
            pieces.append(x[df^i]*(n/n[df^i])[:,None])
        return np.concatenate(pieces,1)
    x=np.stack([d,matched(1),matched(3)],1)
    need(rel(x,vectors(q))<1e-6,'d reconstructed')
    z=np.matmul(vectors(q),v.transpose(0,2,1))
    ref=np.load(cells.D/'gradient.npy')[:,1:4]
    relerr=float(np.sqrt(np.sum((z-ref)**2)/np.sum(ref.astype(float)**2)))
    need(relerr<1e-4,'forward and reverse')
    J=axes(z)
    g=difference(J)
    forecast=axes(ref)
    m=np.abs(difference(forecast))/(costs(forecast).sum(1)+1e-15)
    entries=lines(con.D)
    eq=0
    for j,mode in enumerate(MODES):
        x=axes(np.load(fac.D/'scores.npz')[mode][:,[2,18,20]])
        correct=difference(x)
        sel=entries[N*j:N*(j+1)]
        equal(correct,[r['truth'] for r in sel])
        equal(m,[r['margin'] for r in sel])
        for i,name in enumerate(FRAMES):
            ix=slice(680*i,680*(i+1))
            r=read(rev.D/'conclusion.json')[mode][name]
            equal(compare0(g[ix],correct[ix]).mean(),r['full']['acc'][0])
            equal(eqR(x[ix,1:]-x[ix,:1],J[ix,1:]-J[ix,:1]),r['full']['R'][0])
            co=read(con.D/'conclusion.json')[mode][name]
            h=compare0(difference(forecast)[ix],correct[ix])
            equal(h[m[ix]>=.30].mean(),co['accepted']['acc'][0])
            equal(h.mean(),co['wins']['ten'][0])
            cor=read(orient.D/'conclusion.json')[mode][name]
            equal(eqR(x[ix,:1]-x[ix,1:],J[ix,1:]-J[ix,:1]),cor['full']['R'][0])
            eq+=5
    return dict(relative=relerr,equations=eq,matrices=len(v),records=len(entries))
def checkpool(q):
    rows=q['cases'][DEV:]
    p=np.load(pool.D/'choices.npz')
    S=np.load(pool.D/'scores.npz')['local']
    a=np.load(rev.D/'full.npy').astype(float)[DEV:]
    d=vectors(q)[:,0]
    kernels=[]
    for l in HEAD:
        x=audit.bits(np.load(span.D/f'b{l}.npz')['O']).astype(float)
        kernels.append(x.T@x)
    # Rebuild candidate sets by lexical register and field, never from the gold pairing.
    lookup={}
    for i,r in enumerate(rows):
        lookup.setdefault((r['field'],i//680,r['name']),[]).append(i)
    checks=0
    for i,r in enumerate(rows):
        ids=lookup[(r['field'],i//680,'taxon' if r['name']=='common' else 'common')]
        piece=[]
        for j,g in enumerate(kernels):
            x=d[:,128*j:128*(j+1)]
            length=lambda v:np.sqrt(np.einsum('ij,ij->i',v@g,v))
            piece.append(x[ids]*(length(x[i:i+1])/length(x[ids]))[:,None])
        v0=np.hstack(piece)
        cost=dist2(axes((v0-d[i])@a[i].T))
        equal(cost,S[i])
        need(ids[cost.argmin()]==p['local'][i],'identity')
        checks+=len(ids)
    return checks
def checkcontest(q):
    r=read(contest.D/'conclusion.json')
    z=np.load(contest.D/'scores.npz')
    v=audit.decisions(z['native'],q)
    for i,row in enumerate(lines(contest.D)):
        need(row['case']==q['cases'][DEV+i]['case_id'] and list(v[i])==[row[k] for k in contest.ARMS],'answers')
    x=np.load(contest.D/'vectors.npy').astype(float)
    j={k:np.load(rev.D/(k+'.npy'))[DEV:].astype(float) for k in ['full','noS','no34']}
    def apply(k,dx):return axes(dx@j[k].transpose(0,2,1))
    y=apply('full',x[:,2:4]-x[:,1:2])
    delta=x[:,4:6]-x[:,1:2]
    num=0
    for mode in MODES:
        a=axes(z[mode])
        for i,name in enumerate(FRAMES):
            ix=slice(i*680,(i+1)*680)
            b0=a[ix];t0=r[mode][name]
            err=dist2(b0[:,4:17]-b0[:,3:4])
            for col,k in enumerate(contest.ARMS[4:17]):
                equal(err[:,col].mean(),t0[k]['mean'])
                equal(1-err[:,2].sum()/err[:,col].sum(),t0[k]['gain'][0])
                equal(compare0(err[:,col]-err[:,2],np.ones(680)).mean(),t0[k]['win'][0])
                num+=3
            equal(compare0(dist2(y[ix,1])-dist2(y[ix,0]),err[:,1]-err[:,0]).mean(),t0['binary']['local'][0]);num+=1
            for k,start in [('noS',17),('no34',20)]:
                dy=(b0[:,start+1:start+3]-b0[:,start:start+1])-(b0[:,6:8]-b0[:,3:4])
                dp=(apply('full',delta)-apply(k,delta))[ix]
                equal(eqR(dy,dp),t0['causal'][k]['R'][0]);num+=1
    report={}
    for i,row in enumerate(q['cases'][DEV:]):
        if row['case_id'].endswith('main.305.flower.common.NP'):
            actual=axes(z['native'][i])
            report[row['case_id']]={k:float(dist2(actual[contest.idx(k)]-actual[3])) for k in ['true','sibling','local','V']}
    return dict(equations=num,votes=int(v.size),example=report)
def checkroute(q):
    rep=read(route.D/'conclusion.json')
    scores=np.load(route.D/'pred.npz')
    checks=0
    for tag,mod,seq in route.readouts():
        for l in [5,20]:
            p=scores[tag+str(l)+'local']
            for mode,raw in seq:
                z=axes(raw)
                if tag=='large':
                    y=z[:,mod.ARMS.index('live'+str(l))]-z[:,1]
                else:
                    c=mod.ARMS.index('live'+str(l)+'-')
                    y=(z[:,c+1]-z[:,c])/2
                def interaction(a):
                    u=a[::8]-a[2::8]-a[4::8]+a[6::8]
                    v=a[1::8]-a[3::8]-a[5::8]+a[7::8]
                    return np.hstack([u,v])
                for i,name in enumerate(FRAMES):
                    a=slice(i*680,(i+1)*680)
                    r=rep[tag][mode][name][str(l)]
                    equal(eqR(y[a],p[a]),r['single']['local']['R'][0])
                    equal(eqR(interaction(y[a]),interaction(p[a])),r['interaction']['local']['R'][0])
                    checks+=2
    return checks
def main():
    disk(BASE);prior94()
    stages=dict(margin=bad(con.failed,con.BAD,'ValueError: contrast'),
                matrix=bad(rev.failed_gpu,rev.BAD,'resources or duration'))
    for mod in [con,rev,orient,pool,contest,route]:
        key=mod.ROOT.name;stages[key]=audit.stage(mod)
        _,q,s=mod.design()
        need(s==read(mod.D/'selection.json'),'settings')
        rep,tab,summary=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'replay '+key)
        src.write_csv(mod.D/'cases.csv',tab);src.write_csv(mod.D/'pairs.csv',summary)
    for x,y in [(con,rev),(rev,pool),(pool,contest),(rev,orient),(contest,route)]:
        need(stages[x.ROOT.name]['index']==y.PAR and stages[x.ROOT.name]['end']<=stages[y.ROOT.name]['start'],'parents')
    with threadpool_limits(limits=2):
        counts=dict(matrix=checkmat(q),rank=checkpool(q),intervention=checkcontest(q),route=checkroute(q))
    out=dict(stages=stages,counts=counts,previous=REF94,script=file_sha(HERE/'p4494_verify.py'),
         bytes=sum(v['bytes'] for v in stages.values()),scope='same node only, no registration or upload',
         failed_steps=dict(margin='use contrast',matrix='use reverse, vector R only from orientation'))
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'manifest')
    print(parent.now(),counts,out['bytes'],file_sha(dest))
if __name__=='__main__':main()
