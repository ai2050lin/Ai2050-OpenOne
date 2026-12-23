"""Same-machine consistency. Rebuild scalar endpoints from raw scores using explicit genus weights."""
from p4555_base import *
def main():
    prev()
    tags='panel survey freeze measure components effects heads headtest sensitivity windows timing balanced dose calibrate locality context'.split()
    success={k:verify(k)for k in tags};checks=Counter();times={}
    for k in tags:
        p=read(D/k/'offline_plan.json')
        require(p['receipt']is None and p['phase']==4555 and p['offline']and not p['environment']['archive']and all(success[j]==h for j,h in p['dependencies'].items()),'chain')
        if p['design'].get('cuda'):
            d=D/k/'local';lines=(d/'output.log').read_text('utf8').splitlines()
            require('saving'in lines[-1]and sum(' B'in l for l in lines)==40 and read(d/'runtime.json')['plan']==sha(d.parent/'offline_plan.json'),k)
            times[k]={field:max(float(z.split(field+'=')[1].split()[0])for z in lines)for field in ['peak_MiB','elapsed_s','shared_MiB']}
    def eq(x,y,label):
        require(np.allclose(np.asarray(x,dtype=float),y,rtol=2.e-8,atol=2.e-9),str((label,x,y))[:120])
        checks[label]+=1
    def weights(items):
        g=[v['genus'] for v in items]
        return np.array([1/(len(set(g))*g.count(i))for i in g])
    def loss(y):
        # input [pair,variant,order,recipient,owner,arm,11] 
        delta=(y[:,:,:,:,0]-y[:,:,:,:,1]).mean(2)
        move=delta-delta[:,:,:,:1]
        return np.var(move,axis=-1)*move.shape[-1]
    def hit(x):return np.select([x>1.e-11,x< -1.e-11],[1.,0.],default=.5)
    def comps(t,err,j,k,w):
        a,b,c=[err[...,u]for u in [j,k,k+1]]
        def mean0(x):return w@x.reshape(len(w),-1).mean(1)
        eq(t['W'],mean0(hit(c-b)),'W')
        eq(t['G'],1-mean0(b)/mean0(a),'G')
        eq(t['gap'],(mean0(c)-mean0(b))/mean0(a),'gap')
    rec=panel();i,n,r=rec['idx'];old=rec['recs'][i:i+n]
    supplement=read(D/'balanced/local/input.json');fresh=supplement['items']
    for key in ['subj','code','names']:
        def ids(rows):return set(q for x in rows for j in x[key] for q in (j if type(j)==list else [j]))
        require(not ids(fresh)&ids(rec['recs']),key)
    for j,row in enumerate(supplement['rows']):
        a,b,c,l=row['pos'][-4:]
        require(l==c+6==len(row['ids'])-1 and b==c-1 and a<=b and row['pos']==supplement['rows'][j^1]['pos'],'suffix')
        checks['balanced']+=1
    survey=field('survey')['score'][i:]
    ref=np.load(SRC53/'natural/local/field.npz')['pairs'].reshape(-1,2,2,2,15)[[v['original']for v in old],::-1]
    require(np.array_equal(ref,survey[:n,:,:,0]),'previous')
    for source,dest,methods in [('components','effects',dict(full=1,content=1,mass=1)),('heads','headtest',dict(selected=1,control=4)),
                                ('windows','timing',dict(early=1,middle=4,later=9,last=12))]:
        f=field(source);y=f['score']
        require(not f['replay'].any()and all(np.isfinite(f[t]).all()for t in f),'replay')
        for arm in ([0,7,8,15]if source=='windows'else [0]):
            require(np.array_equal(y[...,arm,:],survey),'identical')
        err=loss(y[...,:11].astype(float))
        for t in table(dest,'joint'):
            key=t['group']
            if key not in ('main','same','diff','assay'):continue
            mask=np.array([x['part']=='assay'if key=='assay'else x['part']=='main'and(key=='main'or x['same']==(key=='same')) for x in rec['recs'][i:]])
            w=np.ones(r)/r if key=='assay' else weights([x for m,x in zip(mask,old)if m])
            j=methods[t['method']];k=dict(content=4,mass=6).get(t['method'],j+1)
            comps(t,err[mask],j,k,w)
            eq(t['nAll'],(hit(err[mask,...,k+1]-err[mask,...,k])==1).all((1,2)).sum(),'nAll')
    shm=field('heads')['score'];touched=(shm[...,0,:]!=shm[...,7,:]).any(-1)
    require(np.array_equal(touched.any((1,2,3,4)),field('sensitivity','comparison')['exclude']),'sham')
    q=field('dose');y=q['score']
    require(not q['replay'].any()and np.isfinite(y).all(),'dose')
    ref=field('components')['score'][:n].reshape(2*n,2,2,2,8,15)
    require(np.array_equal(np.take(y[:2*n],[0,1,6,7],axis=-2),ref[...,:4,:]),'repeat')
    for k,amp in [(2,.125),(4,.25),(6,1)]:
        a=q['dose'][...,k];b=q['dose'][...,6]
        require(np.allclose(a,b*amp**2,rtol=5.e-5,atol=1.e-7),'target amplitude')
    for name,items,sl,h in [('list',old,slice(0,2*n),2),('solo',fresh,slice(2*n,None),1)]:
        sim=q['sim'][sl].reshape(len(items),h,6,2)
        raw=y[sl,...,:11].astype(float).reshape(len(items),h,2,2,2,8,11)
        full=loss(raw);noWhite=loss(raw[...,[0,1,2,3,4,5,6,7,8,10]])
        top=np.argmax(raw,axis=-1);top[(raw==raw.max(-1,keepdims=True)).sum(-1)>1]=-1
        correct=top==np.array([v['gold']for v in items])[:,None,None,None,:,None]
        for file,tab in [('calibrate','estimate'),('calibrate','behavior'),('locality','white'),('locality','identity')]:
            for t in table(file,tab):
                if t['panel']!=name:continue
                mask=np.array([t['group']=='all'or v['same']==(t['group']=='same')for v in items])
                w=weights([v for v,u in zip(items,mask)if u])
                if tab=='identity':
                    idx=[0,4,8,12,16,20].index(int(t['hs']))
                    eq(t['matched'],w@hit(sim[mask,:,idx]).mean((1,2)),'matched')
                    continue
                k={.125:2,.25:4,1.:6}[float(t.get('dose')or t['scale'])]
                if tab=='behavior':
                    flags=correct[mask];ok=flags[...,0];cut=flags[...,1]
                    eq(t['natural'],ok.sum(),'hit');eq(t['perfect'],ok.all((1,2,3,4)).sum(),'perfect')
                    eq(t['matchedBack'],(ok&~cut&flags[...,k]).sum(),'back')
                    eq(t['matchedLost'],(ok&~flags[...,k]).sum(),'lost')
                else:
                    err=full if t.get('keepWhite','True')=='True'else noWhite
                    loc={'common':0,'scientific':1,'both':slice(None)}[t.get('receiver','both')]
                    comps(t,err[mask,:,loc],1,k,w)
    for t in table('context','interactions'):
        if t['group']!='all':continue
        src=t['context'];k={'B0-11':1,'B12-19':4,'B20-27':9,'B28-35':12,'B12-35':1}[t['method']]
        if src.startswith('solo'):
            arr=y[2*n:,:,int(src=='soloScientific'),:,:,:11].astype(float);w=weights(fresh)
        else:
            ar=field('components' if t['method']=='B12-35'else 'windows')['score'][:n,:,:,0,:,:,:11].astype(float)
            arr=ar.mean(2) if src=='listCommon'else ar[:,int(src[-1])];w=weights(old)
        change=arr[:,1]-arr[:,0];u=change[:,0]-change[:,1]
        def energy(v):return w@np.var(v,axis=-1)
        base=energy(u[:,0]);res=energy(u[:,k])
        eq(t['lostProjection'],(base+energy(u[:,0]-u[:,k])-res)/(2*base),'context')
        eq(t['differential'],base/(2*w@np.var(change[:,:,0],axis=-1).sum(1)),'context')
    for t in table('calibrate','prediction'):
        if t['group']!='all':continue
        j=[0,4,8,12,16,20].index(int(t['hs']));v=int(t['receiver'])
        X=raw[:,0,1,v,0]-raw[:,0,1,v,1]
        se=11*np.var(X-X[:,:1],-1)
        outcome=hit(se[:,5]-se[:,4]);choose=hit(sim[:,0,j,0])
        eq(t['accuracy'],weights(fresh)@(outcome*choose+(1-outcome)*(1-choose)),'predict')
    result=dict(phase=4555,success=success,code={x.name:sha(x)for x in sorted(HERE.glob('p4555_*.py'))},parent=PREV,archived=False,independentNode=False,offline=True,runtime=times,tests=dict(checks),
                shamRows=int(touched.sum()),shamMax=float(abs(shm[...,0,:]-shm[...,7,:]).max()))
    dest=D/'final.json'
    if dest.exists():require(read(dest)==result,'identity')
    else:check_write(D,2**20);save(dest,result)
    print(sum(checks.values()),checks,times,sha(dest))
if __name__=='__main__':main()
