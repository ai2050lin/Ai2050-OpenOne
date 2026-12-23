"""P4582 offline development data. Complete the missing natural residual stream only."""
from p4580_gpu import *
R82=P/'p4582'
DEV=R82/'dev1/local'
PRE80='0f395ad6340924017247b6b99d42414cd6a880b6ba42625398d85d423e0cba1f'
T80=ROOT80/'trace1/local'
D77=HOME/'cross2/local'
def initial82(stage):
    check_write(P,14*2**30)
    check(ROOT80/'final.json',PRE80)
    src=T80.parent/'offline_plan.json'
    check(src,jsonread(T80/'index.json')['plan'])
    prior=jsonread(src)
    for n,h in prior['code'].items():check(Path(__file__).with_name(n),h)
    p=freeze79(stage)
    p.update(parent=PRE80,phase=4582)
    need(p['snapshot']==prior['snapshot'] and p['design']['bank']==prior['design']['bank'],'snapshot')
    for n in ['p4579_gpu.py','p4580_gpu.py',Path(__file__).name]:
        p['code'][n]=sha(Path(__file__).with_name(n))
    return p
def oldrows():
    return [r for fr in jsonread(T80.parent/'offline_plan.json')['design']['bank']['sets']for r in fr[::2]]
def valid(rows):
    return np.arange(11)<np.array([r['pos'][6]-r['pos'][4]for r in rows])[:,None]
def bits82(t,x):return x.contiguous().view(t.uint16).cpu().numpy()
def references(key):
    vals=[]
    for f,rows in enumerate(jsonread(T80.parent/'offline_plan.json')['design']['bank']['sets']):
        if key=='h8':
            file=D77/f'h8_{f}.npy'
            check(file,jsonread(D77/'index.json')['files'][file.name])
            vals.append(np.load(file,mmap_mode='r')[::2,0][valid(rows[::2])])
        else:
            a=[]
            for c in range(2):
                file=T80/f'V_{f}_{c}.npy'
                check(file,jsonread(T80/'index.json')['files'][file.name])
                a.append(np.load(file))
            vals.append(np.concatenate(a)[np.nonzero(valid(rows))[0]%2==0].reshape(-1,2,1024))
    return np.concatenate(vals)
def dev(p,d):
    t,old,log=b.entry(d)
    rows=p['design']['rows']
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        batches,m,rot=b.packed(t,net,old,rows)
        net.net.model.embed_tokens.to_empty(device='meta')
        ii=t.arange(8,device='cuda')
        for l in range(27):
            with net.block(l)as L:
                a=[];u=[]
                for item in batches:
                    x,k,_=item
                    y,kv,post=core(t,net,L,x,rot,m)
                    item[0]=y
                    sel=k[:,4:5]+t.arange(11,device='cuda')
                    if l==26:
                        v=kv[2][:,::5].transpose(1,2)
                        a.append(v[ii[:,None],sel].reshape(8,11,1024))
                    elif l in range(7,20):
                        a.append(pad(t,y)[ii[:,None],sel])
                        if l>=8:u.append(post[ii[:,None],sel])
                def pack(z):return bits82(t,t.cat(z))[valid(rows)]
                if l==7:need(np.array_equal(pack(a),references('h8')),'P4577')
                if l==26:need(np.array_equal(pack(a),references('v')[:,0]),'P4580')
                if u:
                    np.save(d/f's{2*l-15}.npy',pack(u));np.save(d/f's{2*l-14}.npy',pack(a))
            t.cuda.empty_cache();log(f'dev B{l}',l+1,27)
if __name__=='__main__':
    p=initial82(sys.argv[-1])
    p['design']=dict(rows=oldrows(),scope='Existing 580 species, both forms and old templates flower focus. Collect missing F only after both residuals B8:19 for cross-direction fits. BF16 CUDA single model serial <1h no uploads. Verify real-token hs8 and V26 exact. 24 arrays in valid order. Prior V-only projections cannot recover coordinate changes.',
        compare='Development only. Fit low rank updates using current, causal prefix history and multiplicative features. Test step vs free rollout from F hs8, target F and D=F-E V26. Baseline position, own embedding, paired history, direct hs8, additive, no fitted labels on blind. Freeze full test criteria before any blind forward.')
    b.gpu.__globals__['D']=R82
    b.gpu(p,dev)
