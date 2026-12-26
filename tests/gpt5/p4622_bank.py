from p4622_base import *
def run():
    with t.no_grad():
        X,D,h=source5()
        rows=np.arange(612).reshape(51,12)[:,:4].flatten()
        xx=X[rows].clone();x=h[rows].clone()
        w=s.W
        ref=D.reshape(51,7,4,w,s.H)[:,0].reshape(204,w,s.H).clone()
        del D,h,X
        cache=fwd(x,True,4,.45)
        last=t.tensor([len(r['ids'])-1 for r in read(B/'rows.json')[:612]],device='cuda')[rows]
        y=s.score(x,last).cpu().numpy()
        anchor=y[:,:11].argmax(1)
        other=np.array([[k for k in range(11)if k!=j]for j in anchor])
        labels=np.stack([np.repeat(anchor,10),other.flatten()],1)
    grad=backward(x,last,np.arange(204).repeat(10),labels,cache,14,16).view(204,10,w,s.H)
    with t.no_grad():
        ext=t.cat([grad,t.zeros_like(grad[:,:1])],1)
        def pos(k):
            ix=t.tensor(np.where(k[:,None]==other,np.arange(10),10).min(1),device='cuda')
            return ext[t.arange(204),ix]
        err=float(abs(pos(g[test].repeat(4))-pos(new[test].repeat(4))-ref).max())
        print('target gradient',err);assert err<.002
        np.savez(s.out/'full.npz',y=y,rows=rows,labels=labels)
        np.save(s.out/'grad.npy',grad.cpu().numpy())
        write(s.out/'audit.json',dict(grad=err))
if __name__=='__main__':start(run)
