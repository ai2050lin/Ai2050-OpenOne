from p4635_grad import *
@t.no_grad()
def run(doc):
    f=done('test1');p=done('grad2');ii=read(f/'audit.json')['ix']
    rr=[doc['rows'][j]for j in ii]
    def key(o):return o['group'],o['gold'],o['form'],o['n']
    choices={i:sorted([j for j,b in enumerate(rr)if key(b)==key(o) and b['id']!=o['id']],key=lambda j:h34(str(i)+'/'+str(j)))for i,o in enumerate(rr)}
    sel=[i for i,z in choices.items()if z];other=[choices[i][0]for i in sel]
    write(s.out/'pairs.json',dict(sel=sel,other=other,pool={str(i):choices[i]for i in sel}))
    assert len(sel)==166
    ix=[ii[i]for i in sel];r=[rr[i]for i in sel]
    x,last=inp(r);del x
    n=t.tensor([o['n']for o in r],device='cuda')
    h=t.from_numpy(np.load(done('early1')/'hs14.npy',mmap_mode='r')[ix]).cuda()
    d=t.from_numpy(np.load(f/'d.npy',mmap_mode='r')[2].reshape(len(rr),2,11,-1)[sel]).cuda()
    def dot(a,b):return (a*b).sum((-1,-2),keepdim=True)
    def unit(a):return a/dot(a,a).sqrt().clamp_min(1e-10)
    grad=unit(t.from_numpy(np.load(p/'grad.npy')).cuda())
    pred=unit(t.from_numpy(np.load(J/'ghat.npy')[ii]).cuda())
    g=grad[sel]
    c=unit(t.stack([grad[choices[i]].mean(0)for i in sel]))
    res=unit(g-c*dot(c,g))
    def equal(w):return w*dot(g,w).sign()
    def project(w):return dot(d,w[:,None])*w[:,None]
    dc,dr=project(c),project(res)
    amp=dot(d,g[:,None])
    remove=[dc,dr,dc+dr]+[amp*equal(v)[:,None]for v in [grad[other],pred[sel],pred[other],g]]
    z=t.empty(len(remove),len(ix)*2,s.W,s.H,device='cuda')
    for j,v in enumerate(remove):
        z[j]=h.repeat_interleave(2,0)+restore((d-v).flatten(0,1),n.repeat_interleave(2))
    for j in range(14,40):
        s.fwd(z.flatten(0,1),j,40);s.log('specific B'+str(j),3+int((j-13)*3.6))
    y=t.stack([s.score(a,last.repeat_interleave(2))[:,:11]for a in z]).reshape(len(remove),len(ix),2,11).cpu().numpy()
    raw=np.load(f/'y.npy')[:,sel];err=float(abs(y[-1]-raw[[10,15]].transpose(1,0,2)).max())
    assert err<.002 and np.isfinite(y).all()
    def Y(x):return x[...,10].astype(float)-x[...,9]
    np.save(s.out/'y.npy',y);v=Y(raw[5:7]).T;shift=Y(y)-v
    ids=np.asarray([o['id']for o in r]);ff=np.array([r[np.where(ids==j)[0][0]]['group']for j in sorted(set(ids))])
    def agg(x):return cluster(ff,cluster(ids,x.reshape(len(ix),-1).mean(1)))
    def rms(x):return float(np.sqrt(agg(x**2).mean()))
    out=dict(n=len(r),species=len(set(ids)),fam=len(set(ff)),err=err,arms=['common','individual','joint','wrong','pred','predwrong','own'],alpha=ci(agg(dot(g,c).square().cpu().numpy())),rms=[rms(a)for a in shift],remain=[rms(a-Y(raw[0])[:,None])for a in Y(y)],raw=rms(v-Y(raw[0])[:,None]),I=rms(shift[2]-shift[0]-shift[1]),ownWrong=ci(agg(abs(shift[-1])-abs(shift[3]))),predWrong=ci(agg(abs(shift[4])-abs(shift[5]))),energies=[float(agg(dot(a,a).cpu().numpy()).mean()/agg(dot(d,d).cpu().numpy()).mean())for a in remove])
    write(s.out/'summary.json',out)
if __name__=='__main__':launch35(run)
