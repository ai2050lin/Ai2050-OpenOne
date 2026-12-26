"""Exploratory finite-step diagnostic. Uses actual recipient gradients, no latent semantic labels."""
from p4652_atlas import *
def test(tag):
    check_write(B,15<<20)
    tok=Tokenizer.from_file(str((Q if tag=='qwen'else G)/'tokenizer.json'))
    t=tag[0]+'1';j=np.load(B/t/'atlas.npz');a=read(B/(tag+'.json'))
    hits,alias,tail,head=masks(a)
    old=np.load(L/t/'plantgrad.npz')
    steps=np.load(L/t/'plantsteps.npz')
    e=steps['e1'];ids=old['ids']
    z=j['z'];ws,ds=j['u'],j['d'];own=j['ids']
    N=ws.shape[1]
    u,d=steps['uj'][:,:N],steps['dj'][:,:N]
    part=np.zeros_like(d);ee=e.copy()
    for i,o in enumerate(a):
        name=tok.encode(o['name'].split()[0],add_special_tokens=False).ids
        r=o['rows'][0]
        ee[i,np.isin(ids[i],name)]=0
        block=slice(r['start']+len(name),r['end'])
        part[i,block]=d[i,block]
    dose=np.load(B/t/'cal.npz')['scales'][1]
    ee*=((norm(e)/norm(ee))*dose)[:,None,None]
    part*=(np.sqrt(kernel(u,d,u,d)/kernel(u,part,u,part))*dose)[:,None,None]
    y=np.load(B/t/'eval.npz')['scores'].astype(float)
    base=f(y[0],steps['targets'])
    def drift(arm):
        v=f(y[arm],steps['targets'])-base
        return v[:,6]-v[:,7]
    def project(index):
        assign=(ids[:,:,None]==own[index,None,:])&(ids[:,:,None]>=0)
        return np.stack([dot(ee,assign.astype('f')@z[index].sum(1)),kernel(u,part,ws[index],ds[index])])
    p=project(5*I+1)-project(5*I+2)
    rows=[];out={}
    for key,arm,pred in [('TE',5,p[0]),('TW',6,p[1]),('T',4,p.sum(0))]:
        observed=drift(arm)
        # Family-excluded reference for scale only, not a blind forecast.
        ref=np.array([observed[tail&(I//2!=i//2)].mean() for i in I])
        olderr=(observed-ref)**2
        e2=(observed-pred)**2
        out[key]=dict(n=int(tail.sum()),estimate=ci(pred,tail),observed=ci(observed,tail),r=float(np.corrcoef(pred[tail],observed[tail])[0,1]),
            mseImprovement=ci(olderr-e2,tail),rmse=float(e2[tail].mean()**.5),ref=float(olderr[tail].mean()**.5))
        rows.extend(dict(item=a[i]['item'],arm=key,dose=dose[i],linear=pred[i],observed=observed[i],otherFamilyMean=ref[i])for i in I[tail])
    print(tag,out)
    sheet(tag+'_linear.csv',rows)
    write(B/(tag+'_linear.json'),out)
if __name__=='__main__':test(sys.argv[1])
