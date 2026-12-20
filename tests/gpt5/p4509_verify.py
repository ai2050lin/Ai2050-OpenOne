"""P4509 independent score reductions, link verification, and selected examples."""
from p4509_scores import *
import p4509_secondary as sec,p4509_pool as pool
import p4509_scores as scores,p4509_split as split
import json
def check_curve():
    raw={};n=0
    for name,path in [('f',D),('s',L/'source'),('c',L/'cells')]:
        raw[name]=dict(np.load(path/'scores.npz'))
    main=read(D/'conclusion.json')['tests']
    extra=read(SD/'conclusion.json')['tests']
    oof=np.load(sec.LOC/'predictions.npz')
    effects=read(sec.LOC/'conclusion.json')
    for mode in ['native','tail32']:
        for j,fr in enumerate(FRAMES):
            a=[verify.color(z[mode][j*680:j*680+680]) for z in raw.values()]
            for kind in ['single','double']:
                def transform(y):
                    if kind=='single':return y
                    x=y.reshape(85,2,2,2,*y.shape[1:])
                    return (x[:,0,0]-x[:,0,1])-(x[:,1,0]-x[:,1,1])
                f,s,c=([transform(v[:,i]) for i in range(32)] for v in a)
                key='_'.join([mode,'ten',fr,kind]);r=main[key];u=extra[key]
                for i,w in [(4,'fixedD'),(5,'fixedE'),(6,'D'),(7,'E'),(8,'D28'),(9,'D30')]:
                    eq(score0(f[3 if i<6 else 1]-f[0],f[i]-f[0]),r[w]['R'][0]);n+=1
                for target,k in [(1,'T'),(3,'E')]:
                    for i in [4,5,*range(8,14),26,27,28,29]:
                        eq(score0(s[target]-s[0],s[i]-s[0]),u[k+'_'+SRC[i]]['R'][0]);n+=1
                for a0,w in enumerate(['copy','restore']):
                    t=f[14+a0]-f[a0]
                    for i,label in [(16,'one_@_rot1'),(18,'k16_@_random128'),(20,'k128_@_rot128'),(22,'k1024_@_random128')]:
                        eq(score0(t,f[i+a0]-f[a0]),r[label.replace('@',w)]['R'][0]);n+=1
                    for k,y in [('k16',c[4+a0]-c[a0]),('rest',t)]:
                        for i,h in [(2,'scaledNorm'),(6,'rotTrio'),(14,'r8362'),(16,'r7339'),(18,'r15391')]:
                            eq(score0(y,c[i+a0]-c[a0]),u[k+'_'+CELLS[i+a0]+'_'+h]['R'][0]);n+=1
                    for k in sec.sets():
                        y=transform(oof[k+'_'+w][j*680:j*680+680])
                        eq(score0(t*(1-2*a0),y),effects['lens']['_'.join([mode,fr,kind,w])][k]['R'][0]);n+=1
    for g,a in effects['aliases'].items():
        for k,z in a.items():
            m=np.array(z['margins'])
            eq((m.min(1)>1.e-9).sum(),z['strict']);n+=1
    return n
def account(q):
    z=np.load(D/'rank.npz')
    eq(np.linalg.norm(z['projection'].astype(float),axis=0)/z['norm'],z['strength'])
    need(len(set(z['order']))==17407 and 9998 not in z['order'] and np.all(np.diff(z['strength'][z['order']])<=0),'rank')
    steps=[np.load(D/f'step{l}.npy',mmap_mode='r') for l in range(28,35)]
    need(np.array_equal(steps[-1][:,0],np.load(D/'x.npy')),'X')
    x=f64(steps[-1][:,0])
    p=np.load(D/'direct.npy')
    def delta(a):return a[:,1]-a[:,0]
    m=0;att=0;values={}
    for j,a in enumerate(steps):
        y=f64(a[:,0]);r=f64(a[:,1])
        if j<6:m+=delta(r)-delta(y)
        att+=delta(y)-(delta(last) if j else 0)
        last=r
    eq(att+m,delta(x))
    components={'D':p.sum(1),'E':delta(x)-p.sum(1),'A':att-p.sum(1),'M':m}
    eq(components['A']+components['M'],components['E'])
    for k,v in components.items():values[k]=float(np.sqrt(np.mean((v*v).sum(1))))
    examples={}
    trials=lines(sec.LOC)
    for i,r in enumerate(trials):
        if not r['k128'] and i!=841:continue
        t=testrows(q)[i]
        e=dict(case=t['case_id'],row=i,noun=t['noun'],prompt=t['text'],reference=t['gold'],peer=testrows(q)[i^2]['noun'],panels={})
        for label,dir0,ids in [('field',D,engine.NAMES),('source',L/'source',SRC),('cells',L/'cells',CELLS)]:
            u=np.load(dir0/'scores.npz')
            for mode in ['native','tail32']:
                y=u[mode][i,:,:11]
                f0,f1=np.load(D/'scores.npz')[mode][i,:2,:11].argmax(1)
                if f0==f1:f0,f1=1,7
                e['panels'][label+mode]=dict(choices=[q['design']['colors'][v] for v in y.argmax(1)],
                    names=ids,scoreDifference=(y[:,f1]-y[:,f0]).tolist(),ids=[int(f0),int(f1)])
        examples[str(i)]=e
    return dict(examples=examples,first16=z['order'][:16].tolist(),rms=values)
@threadpool_limits.wrap(limits=3)
def main():
    q=sec.inputs();checks=check_curve()
    need(read(L/'index.json')['anchors']==check() and inventory()==read(L/'index.json')['files'],'split')
    need(digest(design())==file_sha(R/'offline_plan.json'),'source')
    parts={}
    for root,d in [(ROOT,D),(sec.SEC,sec.LOC),(R,L),(S,SD)]:
        ix=read(d/'index.json');plan=read(root/'offline_plan.json')
        need(ix['plan']==digest(plan) and ix['state']=='completed','plan')
        if d!=L:need(src.inventory(d)==ix['files'],'inventory')
        parts[root.name]=file_sha(d/'index.json')
    need(src.inventory(pool.P)==read(pool.P/'index.json')['files'],'pool')
    scripts={f.name:file_sha(f) for f in sorted(HERE.glob('p4509_*.py'))}
    need(read(S/'offline_plan.json')['code']==scripts['p4509_scores.py'] and read(sec.SEC/'offline_plan.json')['code']==scripts['p4509_secondary.py'],'script')
    data=account(q);out=BASE9/'examples.json'
    if not out.exists():save(out,data)
    need(read(out)==data,'examples')
    info=dict(prior=REF,scope=SCOPE9,scripts=scripts,stages=parts,examples=file_sha(out),checks=checks,
              material=file_sha(pool.P/'index.json'),anchors=verify_input(q),second=check(),receipt=None)
    f=BASE9/'audit.json'
    if not f.exists():save(f,info)
    need(read(f)==info,'drift')
    print(parent.now(),checks,file_sha(f))
if __name__=='__main__':main()
