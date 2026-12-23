"""Full color-margin adjoints, per-parameter Gram matrices without materializing weight gradients."""
from p4585_model import *
taps85=[*range(20),26,34]
def compute(p,d):
    doc,log,ids,x0,score,group,block=data(p,d)
    N,W=ids.shape
    cache=ROOT/'tests/gpt5_temp'/('p4585_'+p['stage'])
    cache.mkdir(exist_ok=False)
    check_write(cache,9*2**30)
    x=x0.clone()
    with t.no_grad():
        for lo in range(0,40,4):
            if lo:np.save(cache/f'{lo}.npy',x.cpu().numpy())
            with group(lo,lo+4)as layers:
                saved=[]
                for chunk in x.split(24):
                    z=chunk
                    for j,L in enumerate(layers,lo):
                        if j==19:saved.append(z.clone())
                        z=block(L,z)
                    chunk.copy_(z)
            if saved:np.save(d/'h19.npy',t.cat(saved).view(96,12,W,5120)[doc['selected']].flatten(0,1).cpu().numpy())
            del saved
            log('forward '+str(lo),lo//4+1,21)
    x.requires_grad_(True)
    y=score(x,slice(None));need(t.isfinite(y).all(),'forward')
    np.save(d/'scores.npy',y.detach().cpu().numpy())
    grad=t.autograd.grad(margin(y).sum(),x)[0]
    del x,y
    chosen=t.tensor(doc['selected'],device='cuda')
    picks=set(doc['selected'])
    kernel={};factors={}
    def gram(x):
        u=x.detach().reshape(-1,12*W,x.shape[-1])
        return t.bmm(u,u.transpose(1,2))
    def pool(a):return a.reshape(-1,12,W,12,W).sum((2,4))
    def reverse(layers,lo,start,x):
        x=x.requires_grad_(True);h=x
        rec={}
        for i,L in enumerate(layers,lo):
            taps=[];h=block(L,h,taps=taps)
            if i in taps85:
                rec.update({f'B{i}{code}':pair for code,pair in zip('VOD',taps)})
        dx,*ds=t.autograd.grad(h,[x]+[z[1]for z in rec.values()],grad[start:start+12])
        if not start:print('aliased',lo,[name for name,dd in zip(rec,ds) if dd.data_ptr()==grad[start].data_ptr()])
        ds=[dd.clone() for dd in ds]
        grad[start:start+12]=dx
        for (name,(a,_)),dd in zip(rec.items(),ds):
            k=pool(gram(a)*gram(dd))
            kernel.setdefault(name,[]).append(k)
            if name in ('B0O','B13D','B19D') and start//12 in picks:
                factors.setdefault(name,[]).append([w.detach()[::6].cpu() for w in (a,dd)])
    for lo in range(36,-1,-4):
        if lo:
            f=cache/f'{lo}.npy'
            hidden=t.from_numpy(np.load(f)).cuda()
            f.unlink()
        else:hidden=x0
        with group(lo,lo+4)as layers:
            for i in range(0,N,12):reverse(layers,lo,i,hidden[i:i+12].detach())
        del hidden
        log('adjoint '+str(lo),20-lo//4,21)
    cache.rmdir()
    # All token occurrences contribute even for the name-restricted row subspace.
    loc=t.arange(W,device='cuda')
    starts=t.tensor([r['start']for r in doc['rows']],device='cuda')
    ends=t.tensor([r['end']for r in doc['rows']],device='cuda')
    isname=(loc>=starts[:,None])&(loc<ends[:,None])
    q=ids.view(-1,12*W)
    eq=q[:,:,None]==q[:,None,:]
    r=eq&isname.view(-1,1,12*W)
    rowsel=r.any(-1)
    e=gram(grad)*eq
    kernel['embedding']=[pool(e)]
    kernel['nameRows']=[pool(e*rowsel[:,:,None])]
    # Donor-specific row restriction, including all occurrences in each donor.
    g=grad.view(-1,12,W,5120)[:,::6]
    a=ids.view(-1,12,W)[:,::6]
    m=isname.view(-1,12,W)[:,::6]
    incl=((a[:,:,:,None]==a[:,:,None,:])&m[:,:,None,:]).any(-1)
    z=grad.reshape(-1,12*W,5120)
    donor=t.bmm((g*incl[...,None]).reshape(len(z),2*W,-1),z.transpose(1,2))
    masked=donor*(a.reshape(-1,2*W,1)==q[:,None,:])
    rowK=masked.reshape(-1,2,W,12,W).sum((2,4))
    t.save(dict(token=a[chosen].flatten(0,1).cpu(),grad=(g*incl[...,None])[chosen].flatten(0,1).cpu()),d/'embedding.pt')
    for k,items in factors.items():t.save(tuple(t.cat(u) for u in zip(*items)),d/(k+'.pt'))
    arrays={k:t.cat(v).cpu().numpy()for k,v in kernel.items()}
    for k,v in arrays.items():
        need(v.shape==(96,12,12)and np.isfinite(v).all()and np.allclose(v,v.transpose(0,2,1),rtol=.001,atol=.001),k)
    arrays['restricted']=rowK.cpu().numpy()
    np.savez(d/'kernel.npz',**arrays)
    pred={}
    for k in ('restricted','B0O','B13D','B19D'):
        mat=arrays[k][doc['selected']]
        if k!='restricted':mat=mat[:,::6]
        den=mat[:,[0,1],[0,6]]
        need((den>0).all(),'den')
        pred[k]=mat*.5/den[:,:,None];pred[k+'_scale']=.5/den
    np.savez(d/'forecast.npz',**pred)
    save(d/'commit.json',dict(time=time.strftime('%F %T')if sys.platform!='win32'else time.strftime('%Y-%m-%d %H:%M:%S'),files={f.name:sha(f)for f in d.iterdir()if f.suffix in ('.npz','.pt','.npy')},protocol=sha(R85/'protocol.md'),panel=sha(MAT)))
    log('sealed',21,21)
if __name__=='__main__':launch(sys.argv[-1],compute,taps=taps85)
