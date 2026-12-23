"""Source cube, ablation, rescues, factorial prediction and uncertainty."""
from p4578_base import *
import csv
abc=['0','A','B','AB','C','AC','BC','ABC']
nwr=['0','N','W','NW','R','NR','WR','NWR']
def summarize(x,ids):
    obs=oriented(x)
    y=center11(obs)
    out={}
    terms={}
    def add(label,num,den):
        need(label not in terms and num.shape==den.shape==(2320,),label)
        terms[label]=(num,den)
    for j,key in enumerate(names):
        base=y[:,j,0]
        goal=y[:,2 if j<2 else 0,0] if j<4 else y[:,4,7]
        delta=goal-base
        d=mse(delta)
        shift=y[:,j]-base[:,None]
        gain=d[:,None]-mse(shift-delta[:,None])
        sn=nwr if j in (1,3)else abc
        tags=sn+[['off','B12','off','B12','B14'][j]]
        stats={}
        sel=(ids[:,None]*4+np.arange(4)).flatten()
        for k,tag in enumerate(tags):
            t=key+'.'+tag
            a=obs[sel,j,k];w=a.argmax(-1)
            stats[tag]=dict(correct=int((w==gold[sel//4]).sum()),tie=int(((a==a.max(-1,keepdims=True)).sum(-1)>1).sum()),
                change=int((w!=base[sel].argmax(-1)).sum()),target=int((w==goal[sel].argmax(-1)).sum()))
            add(t,gain[:,k],d)
            add(t+'.proj',(shift[:,k]*delta).mean(-1),d)
            add(t+'.norm2',mse(shift[:,k]),d)
        out[key]=stats
        if j in (0,2):
            onlyState=d-mse(y[:,2-j,7]-goal)
            add(key+'.inherit',onlyState,d)
            add(key+'.vsState',gain[:,7]-onlyState,d)
        if j in (1,3):
            add(key+'.vsB12',gain[:,7]-gain[:,8],d)
            add(key+'.N-W',gain[:,1]-gain[:,2],d)
            add(key+'.N-R',gain[:,1]-gain[:,4],d)
            if j==3:add(key+'.vsB14',gain[:,7]-(d-mse(y[:,4,8]-goal)),d)
        for bit in (1,2,4):
            add(key+'.drop'+sn[bit],gain[:,7]-gain[:,7-bit],d)
        triple=shift[:,7];dist=mse(triple)
        pred={sn[i]:shift[:,i] for i in range(1,7)}
        pred['sum']=sum(shift[:,i]for i in (1,2,4))
        pred['pair']=sum(shift[:,i]for i in (3,5,6))-pred['sum']
        for lab,p in pred.items():add(key+'.model.'+lab,dist-mse(triple-p),dist)
    c=cube(center11(x))
    H=np.array([[(-1)**((~k&m).bit_count())for m in range(16)]for k in range(16)],float)
    coef=np.einsum('nsi,st->nti',c,H)/16
    need(np.allclose(coef.transpose(0,2,1)@H.T,c.transpose(0,2,1)),'Walsh')
    power=mse(coef)
    den=power[:,1:].sum(1)
    for i in range(1,16):add('W.'+''.join(s for j,s in enumerate('ABCS')if (1<<j)&i),power[:,i],den)
    add('W.joint',den-power[:,[1,2,4,8]].sum(1),den)
    add('W.anyS',power[:,8:].sum(1),den)
    add('W.anyB',power[:,[i for i in range(16)if i&2]].sum(1),den)
    add('off.inherit',mse(y[:,2,8]-y[:,0,8]),mse(y[:,2,0]-y[:,0,0]))
    # Same family bootstrap draws in all paired contrasts, resampling whole species.
    num,den=np.array(list(terms.values())).transpose(1,2,0).reshape(2,N,4,-1).sum(2)
    vals=boot(num,ids)/boot(den,ids).clip(min=1.e-16)
    tab=dict(zip(terms,vals.T))
    for j,key in enumerate(names):
        tags=nwr if j in (1,3)else abc
        for method,idx in [('sum',[1,2,4]),('pair',[3,5,6])]:
            prefix=key+'.model.'
            tab[prefix+method+'.adv']=tab[prefix+method]-np.max([tab[prefix+tags[i]]for i in idx],axis=0)
    return dict(n=len(ids)*4,byArm=out,metrics=dict(zip(tab,ci(np.stack(list(tab.values()),1)))))

def traces(f):
    tab={}
    for l in (13,19,25,31,39):
        a=np.load(D/f'trace_{f}_{l}.npy').astype('f8')
        keys=[1,3] if l==13 else [1,3,4] if l==19 else range(5)
        arr={}
        for j,key in enumerate(keys):
            if key==4:continue
            u,v=a[:,j].sum(0).transpose(2,0,1)
            den=v[0]
            arr[names[key]]=dict(position=(1-v/den.clip(min=1.e-20)).tolist(),power=(u.sum(1)/den.sum()).tolist(),
               g=(1-v.sum(1)/den.sum()).tolist(),den=den.tolist())
        tab[str(l+1)]=arr
    return tab
def run(f):
    x=get(f)
    data={k:summarize(x,ids) for k,ids in splits.items()}
    raw=oriented(x)
    with (OUT78/f'items{f}.csv').open('w',encoding='utf-8-sig',newline='') as o:
        w=csv.writer(o)
        w.writerow(['id','form','cue','name','gold']+[key+'_'+str(s)for key in names for s in range(9)])
        for i,r in enumerate(raw):
            plant=plants[i//4];form=i//2%2
            w.writerow([plant['id'],form,i%2,plant['names'][form],plant['gold'],*r.argmax(-1).flatten()])
    save(OUT78/f'effects{f}.json',dict(groups=data,states=traces(f),code=sha(Path(__file__)),score=sha(D/f'score_{f}.npy')))
    print(f,clock(),{k:round(v[0],4)for k,v in data['all']['metrics'].items()if k.count('.')==1})
if __name__=='__main__':
    with threadpool_limits(limits=4):run(int(sys.argv[-1]))
