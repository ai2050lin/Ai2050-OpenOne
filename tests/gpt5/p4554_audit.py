"""P4554 same-host cross-check of score contrasts, read positions, cuts, masks, and parent hashes."""
from p4554_base import *
from p4554_repair import ARMS as FIRST
from p4554_routes import ARMS as LAST
from p4554_suffix import WINDOWS,POINTS,groups54,select54
from collections import Counter
def audit():
    prev()
    tags='repair dose influence isolated rank windows stability controls routes paths'.split()
    success={k:verify(k)for k in tags}
    for k in tags:
        p=read(D/k/'offline_plan.json')
        require(p['receipt']is None and p['phase']==4554 and p['offline']and not p['environment']['archive']and all(success[j]==h for j,h in p['dependencies'].items()),'chain')
    checks=Counter()
    def eq(a,b,k):
        require(np.allclose(np.asarray(a,dtype=float),b,rtol=1.e-8,atol=1.e-8),k+' '+str(a)[:64]);checks[k]+=1
    def weights(items):
        g=[r['genus']for r in items]
        return np.array([1/(len(set(g))*g.count(e))for e in g])
    def delta(x,n):
        a=x[...,:11].astype(float).reshape(n,2,2,2,-1,11)
        y=np.mean(a[:,:,:,0]-a[:,:,:,1],axis=2)
        return y-y.mean(-1,keepdims=True)
    def loss(x):return np.sum(x*x,axis=-1)
    sel,items,rows=cases54()
    z=load54('routes');q=load54('repair');u=load54('isolated');v=load54('rank','patterns')
    n=len(sel);w=weights(items)
    for i,r in enumerate(rows):
        a,b,c,e,t,_,x,f=r['pos'];peer=rows[i^1]
        require(r['ids'][x:]==peer['ids'][peer['pos'][6]:]and r['ids'][:t]==peer['ids'][:peer['pos'][4]]and f-x==6,'suffix')
    prior=np.load(SRC53/'edge/local/field.npz')['score']
    require(np.array_equal(z['score'][:,0],prior[:,0])and np.array_equal(q['score'][:,:2],prior[:,:2]),'replay')
    for key in ['score','fp']:
        a=delta(q[key],n);e=loss(a-a[:,:,:1])
        for t in tab54('dose','loss'):
            if t['group']!='all'or t['read']!=key or t['arm'] not in FIRST:continue
            h=FIRST.index(t['arm']);r=int(t['reg'])
            eq(t['G'],1-w@e[:,r,h]/(w@e[:,r,1]),'G')
            decisions=q[key][...,:11].reshape(n,2,2,2,len(FIRST),11)
            ok=(np.argmax(decisions,axis=-1)==np.array([v0['gold']for v0 in items])[:,None,None,:,None])&((decisions==decisions.max(-1,keepdims=True)).sum(-1)==1)
            eq(t['rescued'],(ok[:,r,:,:,0]&~ok[:,r,:,:,1]&ok[:,r,:,:,h]).sum(),'rescue')
    keep,bank=select54()
    m=len(bank)
    expect=np.load(SRC53/'natural/local/field.npz')['alone'].reshape(-1,6,15)[keep]
    require(np.array_equal(u['score'][:,0],expect.reshape(-1,15)),'solo F')
    wide=u['wide'];narrow=u['score']
    numerical=dict(narrowMismatch=int((narrow[:,0]!=expect.reshape(-1,15)).sum()),
        wideMismatch=int((wide[:,0]!=expect.reshape(-1,15)).sum()),
        maxHue=float(np.max(abs(wide[:,:,:11]-narrow[:,:,:11]))),
        maxF=float(np.max(abs(wide[:,0,:11]-narrow[:,0,:11]))),
        changed=int((classify(wide[:,:,:11])!=classify(narrow[:,:,:11])).sum()),
        wideNaturalChanged=int((classify(wide[:,0,:11])!=classify(narrow[:,0,:11])).sum()))
    bins={};docs54cached=docs54()['alone']
    for j,k in enumerate(keep):
        for i in range(6):
            row=docs54cached[k*6+i]
            key=tuple(row['pos'][4:7:2]);score=narrow[6*j+i,1]
            require(np.array_equal(bins.setdefault(key,score),score),'leak')
    contrast=v['contrast'];ids=v['pair'];solo=u['score'][...,:11].astype(float).reshape(m,3,2,-1,11)
    out=solo[ids[:,0]]-solo[ids[:,1]]
    out-=out.mean(-1,keepdims=True)
    err=loss(out-out[:,:,:,:1]).mean(2)
    docs=docs54()['test'];ix=[j for j,o in enumerate(docs)if o['changed']]
    w0=weights([docs[j]for j in ix])
    for t in tab54('windows','window'):
        if t['group']!='changed':continue
        r=int(t['reg']);h=list(WINDOWS).index(t['arm'])
        eq(t['G'],1-w0@err[ix,r,h]/(w0@err[ix,r,1]),'window')
    gram=u['gram'];st=0
    for group0 in groups54(bank):
        a=len(group0)*6
        mat=gram[:,:,:,st:st+a*a].reshape(len(POINTS),2,3,a,a);st+=a*a
        require(np.allclose(mat,mat.swapaxes(-1,-2)),'symmetry')
        for j,(s,b)in enumerate(ids):
            if s not in group0:continue
            ia=list(group0).index(s)*6;ib=list(group0).index(b)*6
            for k in range(2):
                left=np.zeros(a);right=np.zeros(a)
                for pos,sign in [(ia,1),(ib,-1)]:
                    left[pos+4:pos+6]=sign/2
                    right[pos+2*k:pos+2*k+2]=sign/2
                raw=(left@mat@right).reshape(-1)
                eq(contrast[10:,j,k].mean((1,2)),raw,'contrast')
    for row in tab54('stability','cases'):
        j=int(row['pair']);k=row['route']
        sources=v['source'].tolist()
        part=contrast[[sources.index(k+str(l)) for l in ([12,20,24]if k=='name'else [12,20,28])],j]
        eq(row['right'],int(np.min(part)>=1.e-11),'stable+')
        eq(row['wrong'],int(np.max(part)<=-1.e-11),'stable-')
    a=delta(z['score'],n)
    for measure in ['sensitivity','shift']:
        for t in tab54('paths',measure):
            if t['group']!='all':continue
            h=LAST.index(t['arm'])
            y=a[:,1]-a[:,0]if measure=='shift'else a[:,int(t['reg'])]
            b=y[:,0]
            eq(t['R'],1-w@loss(y[:,h]-b)/(w@loss(b)),measure)
            eq(t['parallel'],w@((y[:,h]*b).sum(1))/(w@loss(b)),measure)
    runtime={}
    for k in ['repair','suffix','isolated','routes']:
        lines=(D/k/'local/output.log').read_text('utf8').splitlines()
        require(('saving'in lines[-1] or k=='suffix') and sum(' B'in x for x in lines)==40,'progress')
        runtime[k]={field:max(float(z.split(field+'=')[1].split()[0])for z in lines)for field in ['peak_MiB','elapsed_s','shared_MiB']}
    dest=D/'final.json'
    result=dict(phase=4554,success=success,code={x.name:sha(x)for x in sorted(HERE.glob('p4554_*.py'))},parent=PREV,archived=False,independentNode=False,offline=True,runtime=runtime,tests=dict(checks))
    failed=D/'suffix/local/index.json'
    require(read(failed)['state']=='failed' and 'natural replay' in read(failed)['error'] and read(failed)['files']==files(failed.parent),'negative log')
    result['failed']={'suffix':sha(failed)}
    retry=D/'alias/local/index.json'
    require(read(retry)['state']=='failed'and 'TypeError'in read(retry)['error']and read(retry)['files']==files(retry.parent),'diagnostic')
    result['failed']['alias']=sha(retry)
    for tag in result['failed']:
        root=D/tag
        plan=read(root/'offline_plan.json')
        require(all(sha(HERE/k)==h for k,h in plan['code'].items())and sha(root/'offline_plan.json')==read(root/'local/index.json')['plan'],'failure snapshot')
    hard=np.load(SRC53/'relative/local/matrices.npz')['fourMask'][keep]
    j=[o['code'] for o in bank].index('DUMU')
    for l in (12,16,20):
        ok=v['passed'][v['source'].tolist().index('name'+str(l))].all(-1)&hard
        require(ok[j]and ok.sum()==1,'DUMU')
    lookup={r['code']:i for i,r in enumerate(bank)}
    for row in tab54('controls','shuffle'):
        arm='same'if row['same']=='True'else 'all'
        groups0=read(D/'controls/local'/(arm+'.json'))
        eligible=[lookup[x]for a0 in groups0.values()for x in a0]
        key=v['source'].tolist().index(row['level'])
        raw=v['rank'][key].mean(-1) if row['read']=='rank'else v['passed'][key].all(-1).astype(float)
        eq(row['obs'],weights([bank[i]for i in eligible])@raw[eligible],'conditional')
    result['numeric']=numerical
    if dest.exists():require(read(dest)==result,'identity')
    else:check_write(D,2**20);save(dest,result)
    print(sum(checks.values()),checks,runtime,sha(dest))
if __name__=='__main__':audit()
