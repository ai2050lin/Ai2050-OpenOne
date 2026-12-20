"""Test increment from K at fixed P V. Main score, secondary units and endpoint hit sets."""
from p4513_base import *
EF13=BASE13/'effects'
PAIRS13=[('focus','competition'),('K25','K26'),('K5','rest5'),('K1','rest1'),('H32','rest32'),('H12','rest12')]
def endpoint13(q):
    raw=np.load(D13/'scores.npz')
    def best(m):
        y=raw[m][...,:11]
        return np.where((y==y.max(-1,keepdims=True)).sum(-1)==1,y.argmax(-1),-1)
    a=best('native');b0=best('tail32');w=np.where(a==b0,a,-1)
    name=q['design']['colors']
    valid=(w[:,1]>=0)&(w[:,3]>=0)
    changed=valid&(w[:,1]!=w[:,3]);same=valid&~changed
    matches=w==w[:,3:4]
    gain=changed&matches[:,5]&~matches[:,4]
    loss=changed&matches[:,4]&~matches[:,5]
    need([int(x.sum()) for x in [gain,loss,changed,same]]==[419,33,2171,3079],'P4512 endpoints')
    metrics={};items=[];sets=dict(changed=changed,gain=gain,loss=loss,same=same)
    for i,k in enumerate(ARM[:24]):
        v=metrics[k]={}
        for lab,z in sets.items():
            v[lab]=dict(n=int(z.sum()),hit=int(matches[:,i][z].sum()),uncertain=int((w[:,i][z]<0).sum()))
        count=lambda x:x.reshape(2,85,-1).sum((0,2))
        v['vsPV']=ratio(count(changed&matches[:,i])-count(changed&matches[:,4]),count(changed),fam(q))
    ids=np.load(D13/'donors.npy');rows=testrows(q)
    def label(k):
        return name[w[i,k,j]] if w[i,k,j]>=0 else '/'.join([name[a[i,k,j]] if a[i,k,j]>=0 else '*',name[b0[i,k,j]] if b0[i,k,j]>=0 else '*'])
    for i in range(N):
        for j in range(4):
            tag='gain' if gain[i,j] else 'loss' if loss[i,j] else 'changed' if changed[i,j] else 'same' if same[i,j] else 'excluded'
            items.append(dict(case=rows[i]['case_id']+'_'+str(j),index=i,pin=j,donor=int(ids[i,0,j]),noun=rows[i]['noun'],group=tag,
                       **{k:label(r) for r,k in enumerate(ARM[:24])}))
    return metrics,items
def effects13(q,log):
    draw=draw12(q);rows=[];out={}
    top,cases=endpoint13(q);log('top',1,9)
    for j,(key,frame,a,space,whole,w) in enumerate(panels(D13)):
        z={k:w[:,:,i]-w[:,:,4] for i,k in enumerate(ARM)}
        target=z['PKV'];base=z['E27']
        v=out[key]={}
        def run(label,x,c,t=target,ok=True):
            r=trial12(draw,t,x,c,ok);v[label]=r
            rows.append(simple12(key,2526,label,r))
        for k in ['1','5']:run('shift'+k,z['K'+k],z['wrong'+k])
        for k,c in PAIRS13:
            ok=v['shift'+k[1:]]['passed'] if k in ['K1','K5'] else True
            run(k,z[k],z[c],ok=ok)
            run(c,z[c],z[k])
            run(k+'_sum',z[k]+z[c],0*target)
        run('KwithoutV',z['KwithoutV']-z['E25'],0*target)
        run('held',z['queryHeld'],z['K26'])
        run('only',z['queryOnly'],z['K26'])
        run('reunited',z['reunited'],0*target)
        for k in ['focus','competition','K25','K26','K1','K5','PKV','H32','H12']:
            run('vsFull_'+k,z[k],0*base,base)
        if j%8==7:log(key,2+j//8,9)
    return dict(panels=out,top=top),cases,rows
if __name__=='__main__':step13(EF13,effects13,'Attention plan. Descriptive vsFull uses D(E27)-D(PV), additions test nonlinearity. Same is stable E25 to E27, gain and loss refer to PKV vs PV given a changed endpoint. Ties or precision disagreements never count as hits.')
