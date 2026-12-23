"""Exploratory fixed-budget comparison and within-genus forecast audit."""
from p4574_forecast import *
def run():
    check_write(OUT,100*2**20)
    p=jsonread(D74/'protocol.json')
    for key,h in p['inputs'].items():check(ROOT/key,h)
    sub,rows=b.inputs()
    cases=[json.loads(v)for v in np.load(GL/'p4572/plan/cases_meta.npy',allow_pickle=True)]
    spans=[r['ids'][18:r['pos'][5]+1]for r in rows[::2]]+[c['ids'][c['name0']:c['name1']+1]for c in cases]
    E=rowtable('model.embed_tokens.weight',sum(spans,[]))
    x=np.stack([sum(E[t]for t in s)for s in spans])
    lengths=np.array([len(s)for s in spans])[:,None]
    gen=np.array([v['genus']for v in cases[::2]])
    data=np.load(D74/'predictions.npz')
    truth=data['increment_truth']
    z=x[TRAIN:];e=x[:TRAIN]
    train=[e]+[np.load(U/f'clock2/local/steps{i}.npy',mmap_mode='r')[:,1,0].reshape(668,2,-1).mean(1).astype(float)for i in range(8)]
    def design(a,c):
        k,t=kernel(a,c)
        w=np.linalg.solve(k+5120*np.eye(len(k)),t.T).T
        return w+(1-w.sum(1,keepdims=True))/len(w[0])
    def fit(mix):
        h=z.copy();trace=[]
        for i,(a,c) in enumerate(zip(train,train[1:])):
            # Fisher scale follows training only. Reinject the static name key with weight 1-mix.
            def normalized(u,v):
                sd=u.std(0)+1e-8
                return (u-u.mean(0))/sd,(v-u.mean(0))/sd
            key,query=normalized(e,z)
            a0,q=normalized(a,h)
            w=design(key*(1-mix)+mix*a0,query*(1-mix)+mix*q)
            h+=w@(c-a)
            trace.append(float(np.linalg.norm(h-z)/np.sqrt(z.size)))
        return h-z,trace
    guesses={k:data['increment_'+k]for k in ['sum','spelling','genus','length','fixed','recur','ordered','reverse']}
    guesses['direct69']=design(e,z)@(train[-1]-e)
    guesses['direct71']=design(e,z)@(np.load(GL/'p4571/main/field.npz')['name_hs8_A'].reshape(668,2,-1).mean(1)-e)
    need(np.max(abs(guesses['direct69']-guesses['fixed']))<1e-8,'telescoping')
    traces={}
    for mix in (0,.25,.5,.75,1):
        v,trace=fit(mix)
        if mix in (0,1):need(np.max(abs(v-guesses['fixed' if mix==0 else 'recur']))<1e-4,'scaled recurrence')
        else:guesses['mix'+str(mix)]=v
        traces[str(mix)]=trace
    def debias(x):
        # Scoring only. No held-out means used by the predictor.
        r=x.reshape(142,2,-1).copy()
        for g in set(gen):
            i=gen==g
            r[i]-=r[i].mean(0)
        return r.reshape(x.shape)
    keys=['fixed','recur','mix0.5']
    doc={'scope':'Post-hoc. Equal alpha 5120. Permutation p tests correspondence only. Each species is moved with its two names. Within scores subtract each test genus by form from both truth and guesses.','traceRMS':traces}
    for y,pp,key in [(truth,guesses,'full'),(debias(truth),{k:debias(v) for k,v in guesses.items()},'within'),
                     (debias(truth/lengths[TRAIN:]),{k:debias(v/lengths[TRAIN:])for k,v in guesses.items()},'withinMean')]:
        doc[key]=evaluate(pp,y,gen,keys)
        print(key,doc[key]['mse'],flush=True)
    doc['nonsingletons']=sum(int(np.sum(gen==g)>1)for g in gen)
    doc['energyRatio']=float((debias(truth)**2).sum()/(truth**2).sum())
    save(D74/'recurrence.json',doc)
if __name__=='__main__':run()
