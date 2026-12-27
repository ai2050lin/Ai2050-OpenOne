"""Secondary contrasts on the same held-out grid, explicitly exploratory."""
from p4683_atlas import *
def more(tag):
    d=B/tag[0];data=read(B/f'{tag}.json')
    rows=data['rows'][:data['n']]
    g,s,t=labels(rows);ix=np.arange(len(s))
    group=Group(g,t!=s)
    y=dict(np.load(d/'arms.npz'))
    f=np.load(d/'forecast20.npz')
    m={k:endpoint(v.astype('d'),s,t)['margin'] for k,v in y.items()}
    contrasts={}
    for part in ['body','tail','all']:
        a,b,c=[m[part+k] for k in ['K','V','KV']]
        contrasts[part]=group.stat(c-a-b+m['order'])
    v=m['order']-m['J']
    p=f['role']
    change=endpoint(p[:,22:33],s,t)['margin']-endpoint(p[:,11:22],s,t)['margin']
    diag={'kv':contrasts,'sign':group.stat((v<0).astype(float)),'constantSign':float((np.sign(v[t!=s])==-1).mean()),
        'negativeRecall':float((change[(t!=s)&(v<0)]<0).mean()),'positiveRecall':float((change[(t!=s)&(v>0)]>0).mean())}
    for c in ('body','tail'):
        for k in ['K','V','KV']:
            z=y[c+k]-y['order']
            u,w=z[ix,t],z[ix,s]
            r=(z.sum(1)-u-w)/9
            diag[c+k]={'target':group.stat(u-r),'origin':group.stat(w-r)}
    h=np.load(d/'last.npy',mmap_mode='r')[28]
    scale=lambda z:z/np.linalg.norm(z,axis=-1,keepdims=True).clip(1e-12)
    proj=np.load(B/f'{tag}_fit.npz')
    r=np.load(d/'site.npz')['R']
    mu=proj['mu']
    sign=(1-2*(ix%2))[:,None]
    loc=ix//2%2
    offset=(mu[loc]-mu[1-loc])*sign
    ur=scale(r)
    errors=ur-ur[ix^2]
    diag['shiftR2']=group.stat((errors**2).sum(1)-((errors-offset)**2).sum(1),(errors**2).sum(1))
    for key,a in [('before',ur[ix^2]),('after',scale(ur[ix^2]+offset))]:
        actual=ur-ur.reshape(-1,8,r.shape[1]).mean(0)[ix%8]
        guess=a-a.reshape(-1,8,r.shape[1]).mean(0)[ix%8]
        diag[key]=group.stat((scale(actual)*scale(guess)).sum(-1))
    record={}
    if tag=='qwen':
        for i in [352,336]:
            record[str(i)]=rows[i]['text']
    diag['extra']=record
    write(B/f'{tag}_secondary.json',diag)
    print(tag,diag['kv'],diag['shiftR2'],diag['before'],diag['after'],diag['negativeRecall'],diag['positiveRecall'],diag['sign'])
if __name__=='__main__':
    for tag in sys.argv[1:] or models:more(tag)
