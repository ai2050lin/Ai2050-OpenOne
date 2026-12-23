"""Blind paired analysis with cluster uncertainty; all semantics resolved by frozen material."""
from p4582_test import *
import csv
OUT=R82/'analysis'
p=jsonread(PANEL);pl=p['plants'];rows=p['rows']
N=len(pl);fam=np.array([z['family']for z in pl]);keep=~np.isin(fam,['Pinaceae','Cupressaceae','Osmundaceae','Thelypteridaceae'])
novel=np.array([not z['old']for z in pl]);gold=np.array([z['gold']for z in pl])
paired=np.arange(N)<p['stats']['pairs']*2
same=gold==gold[np.arange(N)^1]
l=np.array([list(map(len,z['token']))for z in pl])
ok=l==l[np.arange(N)^1]
owner,j,tokens=rows82(rows);id0=owner//4;frame=owner%2
last=(j+1==valid(rows).sum(1)[owner])
keys=['position','emb_simple','emb','h8_simple','h8','read0_simple','read0',*['roll_'+k for k in M]]
def agg(x,id,sel):
    a=np.zeros((N,*x.shape[1:]),'f8')
    np.add.at(a,id[sel],x[sel]);return a
def ratio(num,den,sel,test=False):
    fams,idx=np.unique(fam[sel],return_inverse=True)
    m=len(fams)
    if not m:return dict(n=0,families=0,p=1.,value=None)
    a=np.zeros((m,2))
    np.add.at(a,idx,np.stack([num[sel],den[sel]],1))
    rng=np.random.default_rng(4582)
    y=rng.multinomial(m,np.full(m,1/m),4000)@a
    need((y[:,1]>0).all(),'nonzero denominator')
    result=dict(n=int(sel.sum()),families=m,value=float(a[:,0].sum()/a[:,1].sum()),ci=np.quantile(y[:,0]/y[:,1],[.025,.975]).tolist())
    if test:
        if m<=15:
            signs=((np.arange(2**m)[:,None]>>np.arange(m))%2)*2-1
            prob=np.mean(signs@a[:,0]>=a[:,0].sum()-1e-10)
        else:
            signs=rng.choice([-1.,1.],(30000,m))
            prob=(1+np.sum(signs@a[:,0]>=a[:,0].sum()-1e-10))/30001
        result.update(p=float(prob),sdUnits=3.34/np.sqrt(m))
    return result
def vmetrics(primary):
    v=un(np.load(TEST/'v.npy'))
    y=np.stack([v[:,0],v[:,0]-v[:,1]],1)
    errs=[]
    for key in keys:
        x=np.load(PRED/(key+'.npy')).reshape(y.shape)
        errs.append(norm2((y-x).reshape(-1,1024)).reshape(-1,2))
    errs=np.stack(errs,2)
    np.save(OUT/'errors.npy',errs)
    report={}
    for tag,which,sel in [('both',j>=0,keep),('new',j>=0,keep&novel),('seen',j>=0,keep&~novel),('end',last,keep),('middle',(j>0)&~last,keep),('all172',j>=0,np.ones(N,bool)),('A',frame==0,keep),('B',frame==1,keep)]:
        e=agg(errs,id0,which)
        z=agg((y.astype(float)**2).sum(2),id0,which)
        stats={}
        for r,t in enumerate(['V','D']):
            metrics={}
            for i,k in enumerate(keys):
                metrics[k]=ratio(e[:,r,0]-e[:,r,i],e[:,r,0],sel)
            for ref in ['roll_add','roll_self','read0','h8','emb']:
                name='against_'+ref
                metrics[name]=ratio(e[:,r,keys.index(ref)]-e[:,r,-1],e[:,r,0],sel,True)
            metrics['againstZero']=ratio(z[:,r]-e[:,r,-1],z[:,r],sel)
            if tag in ('A','B'):primary[t+tag]=metrics['against_roll_add']
            stats[t]=metrics
        report[tag]=stats
    return report
def causal(primary):
    raw=np.load(TEST/'score.npy').astype(float)
    need(raw.shape==(N*4,11,11) and np.array_equal(raw[:,0],raw[:,-1]),'scores')
    logits=center(raw)
    e=((logits-logits[:,9:10])**2).sum(-1).reshape(N,2,2,11)
    pred=raw.argmax(-1).reshape(N,2,2,11)
    out={};s=keep&paired
    with (OUT/'individual.csv').open('w',encoding='utf8',newline='')as fh:
        w=csv.writer(fh)
        w.writerow(['id','form','frame','flower','paired','same','donor_equal','gold',*ARMS82,'F','E_replay','alias_reduction_vs_wrong'])
        for i in range(N):
            for u in range(2):
                for t in range(2):w.writerow([pl[i]['id'],u,t,int(keep[i]),int(paired[i]),int(same[i]),int(ok[i,1-u]),gold[i],*pred[i,u,t],e[i,u,t,3]-e[i,u,t,2]])
    def calc(a,sel):
        den=a[:,0]
        m={n:ratio(den-a[:,i],den,sel) for i,n in enumerate(ARMS82)}
        for lab,i,k in [('alias-wrong',2,3),('norm',4,5),('single',7,8)]:
            m[lab]=ratio(a[:,k]-a[:,i],den,sel,True)
        return m
    for u in range(2):
        for t in range(2):
            key=f'form{u}frame{t}'
            out[key]=calc(e[:,u,t],s&same&ok[:,1-u])
            primary[key]=out[key]['alias-wrong']
    for k,sel in [('same',s&same),('other',s&~same),('all',s)]:
        out[k]=calc(e.sum((1,2)),sel)
        out[k+'Exact']=calc((e*ok[:,::-1,None,None]).sum((1,2)),sel&ok.any(1))
    out['behavior']={}
    for tag,sel in [('main',keep),('strong',keep&np.array([z['strong']for z in pl])),('paired',s)]:
        out['behavior'][tag]=dict(n=int(sel.sum()*4),hit=(pred[sel]==gold[sel,None,None,None]).sum((0,1,2)).tolist(),
          change=(pred[sel]!=pred[sel,:,:,0:1]).sum((0,1,2)).tolist(),prior=int(np.bincount(gold[sel]).max()*4))
    return out
def main():
    check_write(R82,2**30);OUT.mkdir(exist_ok=True)
    need(jsonread(TEST/'index.json')['state']=='completed','test')
    primary={}
    v=vmetrics(primary);effects=causal(primary)
    adj=0.
    for i,(key,r)in enumerate(sorted(primary.items(),key=lambda a:a[1]['p'])):
        adj=max(adj,min(1,(8-i)*r['p']))
        r['holm']=adj
        r['passContrast']=bool(r['families']>=10 and r['ci'][0]>0 and r['value']>=.01 and adj<.05)
    save(OUT/'summary.json',dict(primary=primary,prediction=v,causal=effects))
    print('coverage',keep.sum(),novel[keep].sum(),sums(keep&paired),sums(keep&paired&same),effects['behavior'])
    print('prediction',[(k,round(x['value'],4),round(v['both']['D'][k]['value'],4))for k,x in v['both']['V'].items()])
    print('tests',primary)
def sums(sel):return int(sel.sum()),len(set(fam[sel]))
if __name__=='__main__':main()
