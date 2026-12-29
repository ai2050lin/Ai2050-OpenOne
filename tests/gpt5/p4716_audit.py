"""Recompute scores from pairwise margins and predictions by an independent intercept solve."""
from p4716_score import *
def audit(tag):
    doc=read(R/f'{tag}.json');gs=groups16()
    assert doc==panel16(tag,gs)
    path,d,v,p=testdata(tag)
    cal=dict(np.load(verify16('cal',tag)/'natural.npz'))
    train=dict(np.load(path/'train.npz'))
    log=(path/'progress.log').read_text('utf8')
    assert log.index('predictions sealed')<log.index('arm group 1 B14')<log.index('complete')
    assert (path/'forecast.json').stat().st_mtime_ns<(path/'test0.npz').stat().st_mtime_ns
    scores=read(R/f'{tag}_score.json')
    err={}
    def check(k,x,b,lim=1e-6):
        delta=float(np.max(abs(x-b)))
        assert delta<lim,(k,delta)
        err[k]=delta
    for r in doc['rows']:
        a=r['text'];word=gs[r['g']][r['target']]
        if r['mode'] in ('name','color'):
            assert a.split(' '+a.split()[-2]+' means ')[1].split('.')[0]==word
        elif r['mode'] in ('ordinal','ordColor'):
            j=int(a.split()[-3]=='second')
            if r['frame']=='plain':assert a.split('.')[0].split()[3+2*j]==word
            else:assert a.split('.')[j].split()[-1]==word
        else:assert a.split()[-2]==word
    mask=[r['mode']=='color' and r['frame']=='XY'for r in doc['rows']]
    check('calibration',d['natural'],cal['color'][mask].reshape(N,2,2,2,11),.005)
    check('replay',d['natural'],d['native'][...,::-1,:],.005)
    cfg=read(MODELS[tag]/'config.json')
    h=cfg['hidden_size']//cfg['num_attention_heads']*cfg['num_key_value_heads']
    for j in range(2):
        with np.load(path/f'test{j}.npz') as src:
            check('pairedLengths'+str(j),src['lengths'],src['lengths'][...,:1],.005)
            for a,b in enumerate(np.split(src['offsets'],[h,2*h],-1)):
                check(f'norm{j}_{a}',np.linalg.norm(b.astype(float),axis=-1),src['lengths'][:,a,:,0],.005)
    i1,i2=np.triu_indices(11,1)
    def pairs(z):return z[...,i1].astype(float)-z[...,i2]
    def E(z):return float((z*z).sum())
    def fields(src):
        a=pairs(src['grid']);m=pairs(src['mid'])[...,None,None,:]
        left=a[...,0,:];right=a[...,1,:]
        g=(right-left)/(2*steps[:,None]);length=np.sqrt((g*g).sum(-1,keepdims=True)/11)
        return dict(direction=g/length,gain=length,curvature=((right-m)-(m-left))/steps[:,None]**2,slope=g)
    A=fields(train);B=fields(d)
    for key,y0 in B.items():
        P0=p[key] if key=='gain' else pairs(p[key])
        for j,m in enumerate(methods):
            suf={'names':'e0','shared14':'h14'}.get(m,m)
            matrices=p[suf+'0'][:,int(j!=0)]
            for swap,mat in enumerate(matrices):
                mix=p[suf+'1'][swap]if j not in (0,4)else np.ones((4,4))/4
                check('mix'+m+str(swap),mix.sum(1),1.,1.e-5)
                vals=[]
                for h,G in enumerate(mat.astype(float)):
                    C=np.ones((N+1,N+1));C[:-1,:-1]=G[:,:N]+np.eye(N)*.08;C[-1,-1]=0
                    signed=-1 if swap and key in ('direction','slope')else 1
                    rhs=(signed*np.einsum('uv,avbc->aubc',mix,A[key][:,h])).reshape(N,-1)
                    W=np.linalg.solve(C,np.vstack([rhs,np.zeros((1,rhs.shape[1]))]))
                    pred=np.column_stack((G[:,N:].T,np.ones(N)))@W
                    vals.append(pred.reshape(y0[:,h,swap].shape))
                check(f'fit_{key}_{m}_{swap}',np.stack(vals,1),P0[j,:,:,swap],.0002)
            for l in range(3):
                y=y0[...,l,:];e=y-P0[j,...,l,:]
                r=1-E(e-e.mean(0))/E(y-y.mean(0))
                check(f'R_{key}_{m}_{l}',r,scores['forecast'][key][l]['methods'][m][0],1.e-7)
    t=pairs(d['self'])[:,:,:,None];base=pairs(d['mid'])[:,:,:,None,None]
    x=pairs(d['grid'][...,1,:,:]);w=pairs(d['wrong'])
    for k,z in [('match',x),('negative',x[...,::-1,:]),('wrong',w),('reverseWrong',w[...,::-1,:]),('noise',pairs(d['noise']))]:
        check(k,1-E(z-t)/(4*E(t-base)),scores['rescue'][k]['raw'][0],1.e-7)
    print(tag,len(err),'max',max(err.items(),key=lambda x:x[1]))
    write(R/f'{tag}_audit.json',dict(checks=err,run=read(path/'audit.json')))
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:audit(tag)
