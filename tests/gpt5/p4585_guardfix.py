"""Reversible batched parameter updates, one independent copy per donor and sign."""
from p4585_model import *
GR=R85/'grad2/local'
ARMS=['B19D']
def checkgrad():
    verify85(GR.parent.name)
    z=jsonread(GR/'commit.json');check(MAT,z['panel'])
    for f,h in z['files'].items():check(GR/f,h)
    return sha(GR/'commit.json')
@t.no_grad()
def step(p,d):
    doc,log,ids,x,score,group,block=data(p,d)
    chosen=t.tensor(doc['selected'],device='cuda');n=len(chosen)
    ix=(chosen[:,None]*12+t.arange(12,device='cuda')).flatten()
    orig=t.from_numpy(np.load(GR/'h19.npy')).cuda();del x
    box={'base':orig}
    def expand(a):return a.view(n,1,1,12,*a.shape[1:]).expand(-1,2,2,-1,-1,-1).contiguous().flatten(0,3)
    def load(k):return t.load(GR/(k+'.pt'),weights_only=True,map_location='cuda')
    fc=np.load(GR/'forecast.npz')
    def scale(k):return (t.tensor(fc[k+'_scale'],device='cuda').reshape(-1,1)*t.tensor([1.,-1.],device='cuda')).view(-1,1,1)
    mat=np.load(GR/'kernel.npz')['B19D'][doc['selected']].astype('f8')
    other=mat[:,[6,0],[6,0]]
    coeff=-mat[:,[0,6],[6,0]]/other
    free=mat[:,::6]+coeff[:,:,None]*mat[:,[6,0]]
    rate=.5/free[:,[0,1],[0,6]]
    forecast=free*rate[:,:,None]
    need((rate>0).all()and abs(forecast[:,[0,1],[6,0]]).max()<1e-5,'projection')
    np.savez(d/'projected.npz',pred=forecast,rate=rate,coeff=coeff)
    save(d/'seal.json',dict(file=sha(d/'projected.npz'),time=time.strftime('%Y-%m-%d %H:%M:%S')))
    old=np.load(R85/'step2/local/projected.npz')
    need(all(np.array_equal(old[k],v)for k,v in dict(pred=forecast,rate=rate,coeff=coeff).items()),'forecast unchanged')
    log('projection sealed',1,23)
    for i in range(19,40):
        start={0:'B0O',13:'B13D',19:'B19D'}.get(i)
        if start:
            box[start]=expand(orig)
            a,u=load(start)
            # W' = W + eta * u.T @ a, same matrix at every token, batched over copies.
            def factors(x):return x[:,None].expand(-1,2,-1,-1).flatten(0,1)
            a1=factors(a).transpose(1,2);u1=factors(u)*scale(start)
            box['guard']=expand(orig)
            c=t.tensor(coeff,device='cuda',dtype=u.dtype).reshape(-1,1,1)
            r=t.tensor(rate,device='cuda',dtype=u.dtype).reshape(-1,1,1)*t.tensor([1.,-1.],device='cuda').view(1,-1,1)
            rev=t.arange(len(a),device='cuda')^1
            a2=factors(t.cat([a,a[rev]],1)).transpose(1,2)
            u2=factors(t.cat([u,c*u[rev]],1))*r.reshape(-1,1,1)
        with group(i,i+1)as layers:
            for key,y in box.items():
                for offset in range(0,len(y),24):
                    chunk=y[offset:offset+24]
                    def edit(kind,h):
                        if kind!=start[-1]:return 0
                        j=offset//12
                        aa,uu=(a2,u2) if key=='guard' else (a1,u1)
                        return ((h.reshape(2,-1,h.shape[-1])@aa[j:j+2])@uu[j:j+2]).reshape_as(chunk)
                    chunk.copy_(block(layers[0],chunk,edit if start and key in (start,"guard") else None))
        if start:del a,u,a1,u1
        if i%2==1:log(f'update B{i}',i-17,23)
    result={}
    for key,y in box.items():
        idx=ix if key=='base'else ix.view(n,1,12).expand(-1,4,-1).flatten()
        vals=t.cat([score(y[k:k+24],idx[k:k+24]) for k in range(0,len(y),24)]).cpu().numpy()
        need(np.isfinite(vals).all(),key)
        result[key]=vals.reshape(n,12,11) if key=='base'else vals.reshape(n,2,2,12,11)
    diff=np.max(np.abs(result['base']-np.load(GR/'scores.npy').reshape(96,12,11)[doc['selected']]))
    print('baseline max abs',diff);need(diff<1.e-4,'rollback')
    np.savez(d/'scores.npz',**result);log('rollback',23,23)
if __name__=='__main__':launch(sys.argv[-1],step,commit=checkgrad(),arms=ARMS+['guard'],fix=sha(R85/'correction.md'))
