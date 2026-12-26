from p4619_probe import *
from p4619_solve import verified19
@t.no_grad()
def run():
    for k,h in {**read(N/'lock.json'),**read(N/'solver.json')['files']}.items():assert sha(ROOT/k)==h
    s.init_scores()
    d=verified19('capture1')
    u,lens,hh,gg=inputs19();b=len(test)
    old=np.load(L/'adapter.npz')
    coef=np.load(N/'solver.npz')['coef']
    q=t.from_numpy(np.load(d/'h19.npy')).cuda()
    q=F.pad(q,(0,0,0,s.W-q.size(1))).view(b,8,s.W,s.H)
    lengths=np.array([len(r['ids'])for r in read(N/'rows.json')[:408]]).reshape(b,8)
    end=t.tensor(np.column_stack((lens,lengths)).flatten()-1,device='cuda')
    out=t.empty((9,b,16,s.W,s.H),device='cuda');common=[];rel=[]
    with s.layers(19)as ls:
        for z,i in enumerate(test):
            sl=slice(8*i,8*i+4)
            h,a=s.tapped(ls[0],t.cat([t.from_numpy(hh[sl].copy()).cuda(),u[z],q[z]]))
            grad=t.from_numpy(gg[sl].copy()).cuda()
            out[0,z]=h
            raw=(a.flatten(0,1)@a[:4].transpose(1,2))@grad
            weight=t.tensor(old['coeff'][2,z],device='cuda',dtype=t.float32)
            out[1:3,z]=h[None]+(weight@raw.flatten(1)).view(2,16,s.W,s.H)
            vectors=[];G=[]
            for r in [0,1]:
                p,dd,V,K,K0,rank=guards(a,grad,lens[z],r)
                raw=(a.flatten(0,1)@p.transpose(1,2))@dd
                weight=t.tensor(coef[:,z,r],device='cuda',dtype=t.float32)
                out[3+r::2,z]=h[None]+(weight@raw.flatten(1)).view(3,16,s.W,s.H)
                vectors.append((p.flatten(0,1),dd.flatten(0,1)))
                G.append(np.einsum('ni,ij,nj->n',coef[:,z,r],K,coef[:,z,r]))
            x,y=vectors[0];v,w=vectors[1]
            cross=((x@v.T)*(y@w.T)).reshape(2,s.W,2,s.W).double().sum((1,3)).cpu().numpy()
            ip=np.einsum('ni,ij,nj->n',coef[:,z,0],cross,coef[:,z,1])
            common.append(.5+ip/(G[0]+G[1]))
            rel.append(np.sqrt(np.stack(G,1))/old['norms'][2,z])
            if z%5==0:s.log('weight '+str(i),12+z//4)
    errnorm=abs(np.stack(rel,1)-np.load(N/'solver.npz')['radius']).max()
    assert errnorm<.0001
    del u,q,raw
    x=out.flatten(0,2)
    for j in range(20,40):
        s.fwd(x,j,40)
        s.log('edit B'+str(j),25+int(3.6*(j-19)))
    y=s.score(x,end.repeat(9)).view(9,b,16,11).cpu().numpy()
    np.save(s.out/'scores.npy',y)
    prev=np.load(L/'edit1/scores.npy')[[0,5,6]][:,:,[0,1,2,3,8,9,10,11]]
    err=float(abs(y[:3,:,:8]-prev).max())
    nat=float(abs(y[0,:,8:]-np.load(d/'scores.npy')[:408,:11].reshape(b,8,11)).max())
    write(s.out/'audit.json',dict(replay=err,natural=nat,radius=float(errnorm),common=np.array(common).tolist(),solver=sha(N/'solver.json')))
    assert np.isfinite(y).all() and max(err,nat)<.002
if __name__=='__main__':start19(run)
