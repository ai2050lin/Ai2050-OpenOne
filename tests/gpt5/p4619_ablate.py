from p4619_probe import *
from p4619_solve import verified19
@t.no_grad()
def run():
    assert sha(N/'ablation.md')=='f9d32843857afa139d4d1db184f939de906a56a73216ebb40fdd4ae92616cd9c'
    for k,h in read(N/'lock.json').items():assert sha(ROOT/k)==h
    s.init_scores()
    d=verified19('capture1')
    u,lens,hh,gg=inputs19();b=len(test)
    old=np.load(L/'adapter.npz')
    q=t.from_numpy(np.load(d/'h19.npy')).cuda()
    q=F.pad(q,(0,0,0,s.W-q.size(1))).view(b,8,s.W,s.H)
    rr=read(N/'rows.json')[:408];prev=read(L/'rows.json')
    lengths=np.array([len(r['ids'])for r in rr]).reshape(b,8)
    end=t.tensor(np.column_stack((lens,lengths)).flatten()-1,device='cuda')
    out=t.empty((7,b,16,s.W,s.H),device='cuda');summary=[]
    with s.layers(19)as ls:
        for z,i in enumerate(test):
            sl=slice(8*i,8*i+4)
            h,a=s.tapped(ls[0],t.cat([t.from_numpy(hh[sl].copy()).cuda(),u[z],q[z]]))
            grad=t.from_numpy(gg[sl].copy()).cuda()
            out[0,z]=h
            for r in [0,1]:
                for j in range(3):
                    block=a.clone()
                    for ix in [r,r+2]:
                        row=prev[404+4*i+ix];start=row['start'];last=row['end']
                        assert row['ids'][:last]==rr[8*z+ix]['ids'][:last]
                        if j==1:block[4+ix,start:last]=0
                        if j==2:block[4+ix,last:]=0
                    p,dd,V,K,K0,rank=guards(block,grad,lens[z],r)
                    c=np.linalg.solve(K,np.ones(2));budget=old['norms'][2,z,r]
                    c*=budget/np.sqrt(c@K@c)
                    raw=(a.flatten(0,1)@p.transpose(1,2))@dd
                    change=(t.tensor(c,device='cuda',dtype=t.float32)@raw.flatten(1)).view_as(h)
                    out[1+2*j+r,z]=h+change
                    energy=[]
                    for ix in [r,r+2]:
                        row=prev[404+4*i+ix];start=row['start'];last=row['end']
                        v=change[8+ix,:lengths[z,ix]].square().sum(-1)
                        energy.append([v[:start].sum().item(),v[start:last].sum().item(),v[last:].sum().item()])
                    summary.append(dict(pair=int(i),r=r,mode=j,rank=rank,ratio=float(np.trace(K)/np.trace(K0)),energy=energy,c=c.tolist()))
            if z%4==0:s.log('guard '+str(i),12+z//3)
    write(s.out/'conditions.json',summary)
    x=out.flatten(0,2)
    for j in range(20,40):
        s.fwd(x,j,44);s.log('B'+str(j),29+int(3.4*(j-19)))
    y=s.score(x,end.repeat(7)).view(7,b,16,11).cpu().numpy()
    np.save(s.out/'scores.npy',y)
    err=float(abs(y[0]-np.load(N/'edit1/scores.npy')[0]).max())
    write(s.out/'audit.json',dict(replay=err))
    assert np.isfinite(y).all() and err<.002
if __name__=='__main__':start19(run)
