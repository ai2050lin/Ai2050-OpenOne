from p4638_joint import *
def sources(root):
    ret={}
    for k in ['fit1','test1']:
        p=root/k
        for f in ['hs28.npy','grad.npy','y.npy','V.npy']:
            assert sha(p/f)==read(p/'done.json')[f]
        a=[np.load(p/f,mmap_mode='c')for f in ['hs28.npy','grad.npy','y.npy','V.npy']]
        for j,i in enumerate(read(p/'audit.json')['ix']):ret[i]=(a[0][j],a[1][j],a[2][0,j],a[3][j])
    return ret
def rows38(doc):
    pp=read(I/'dynamic1/info.json')['panel']
    ids=sorted(set(i+h for a,b in doc['pairs']for i in [a,b] for h in [0,1]))
    order={i:k for k,i in enumerate(ids)}
    return pp,ids,order
@t.no_grad()
def run(doc):
    rr=doc['rows'];pp,ids,order=rows38(doc)
    old=read(I/'design.json')['rows']
    assert all(old[i]['ids'][:rr[i]['n']+3]==rr[i]['ids'][:rr[i]['n']+3]for i in ids)
    A,B=sources(I),sources(L);ix=np.array(doc['pairs'])
    X=dev(np.stack([[t0[i][0]for t0 in (A,B)]for i in ids]))
    with s.layers(28)as ls:X=ls[0].input_layernorm(X)
    Y=np.stack([[t0[i][2]for t0 in (A,B)]for i in ids])
    err=max(float(abs(A[i][3]-B[i][3]).max())for i in range(len(old)))
    assert err<.002
    np.save(s.out/'X.npy',X.cpu().numpy());np.save(s.out/'Y.npy',Y)
    def select(o):
        return o[COL.index(1)]-(o[COL.index(c)]if (c:=rr[i]['gold'])!=9 else 0)
    Z=[]
    for i in ids:Z.append([select(t0[i][1])for t0 in (A,B)])
    U=dev(np.array(Z));S=mask35([rr[i]for i in ids])
    idx=t.tensor([[[order[v],order[v+1]]for v in row]for row in ix],device='cuda')
    # axes pair,species,name,question
    f=np.array([rr[i]['group']for i,j in ix]);gen=np.array([rr[i]['genus']for i,j in ix])
    good=np.array([(Y[[order[i],order[i+1],order[j],order[j+1]]].argmax(-1)==rr[i]['gold']).all()for i,j in ix])
    val=np.array([not rr[i]['train']for i,j in ix])
    def measure(z,m):
        g=gen[m];ff=[f[m][g==v][0]for v in sorted(set(g))]
        return ci34(ff,cluster(g,z[m]))if len(g)else None
    out={'verr':err,'correct':int(good.sum()),'held':int(val.sum()),'sets':{}}
    for j,(key,mask)in enumerate([('all',t.ones_like(S)),('name',S),('rest',~S)]):
        u=U*mask[:,None,:,None]
        # Exact parameter-gradient inner products via position Gram, avoiding dense parameter copies.
        def dot(i,a,k,b):
            return ((X[i,a]@X[k,b].transpose(-1,-2))*(u[i,a]@u[k,b].transpose(-1,-2))).double().sum((-1,-2))
        v=t.arange(len(ids),device='cuda');den=t.stack([dot(v,a,v,a)for a in range(2)],1).sqrt()
        def cosine(i,a,k,b):return dot(i,a,k,b)/(den[i,a]*den[k,b]).clamp_min(1.e-12)
        rows=idx[:,:,0];other=idx[:,:,1]
        measures={}
        for name0,ii,jj,a0,b0 in [('sciAcross',rows,rows,0,1),('aliasAcross',other,other,0,1),('wrongSci',rows,rows.flip(1),0,1)]:
            measures[name0]=cosine(ii,a0,jj,b0).mean(1)
        for tag,qs in [('within',[(0,0),(1,1)]),('across',[(0,1),(1,0)])]:
            for k,ij in [('true',other),('wrong',other.flip(1))]:
                measures[tag+k]=t.stack([cosine(rows,a,ij,b)for a,b in qs]).mean((0,2))
            measures[tag+'Gain']=measures[tag+'true']-measures[tag+'wrong']
        measures['sciGain']=measures['sciAcross']-measures['wrongSci']
        out['sets'][key]={}
        for k,val0 in measures.items():
            z=val0.cpu().numpy()
            out['sets'][key][k]=dict(all=measure(z,np.ones(len(ix),bool)),correct=measure(z,good),held=measure(z,val),per=z.tolist())
        s.log('gradient '+key,40+j*25)
    write(s.out/'summary.json',out)
if __name__=='__main__':launch(run)
