"""Independent calculation in all 55 gaps and direct ridge with explicit intercept."""
from p4715_score import *
def audit15(tag):
    d=read(R/f'{tag}.json')
    gs=read(R/'groups.json')
    assert gs==groups15() and d==panel15(tag,gs)
    a=verify15('cal',tag);f=verify15('cross',tag)
    for path,digest in read(f/'forecast.json').items():assert sha(f/path)==digest
    assert (f/'train.npz').stat().st_mtime_ns<=(f/'forecast.json').stat().st_mtime_ns<(f/'test.npz').stat().st_mtime_ns
    log=(f/'progress.log').read_text('utf8')
    assert log.index('forecasts sealed')<log.index('test B14')<log.index('complete')
    cal=dict(np.load(a/'natural.npz'))
    y,t,pr=[dict(np.load(f/(k+'.npz'))) for k in ['test','train','forecast']]
    z=read(R/f'{tag}_score.json')
    assert all(np.isfinite(v).all()for b in [y,t,pr,cal]for v in b.values())
    err={}
    def check(k,x,b,lim=1e-5):
        delta=float(np.max(abs(x-b)))
        assert delta<lim,(k,delta)
        err[k]=delta
    for i,row in enumerate(d['main']):
        x=row['text'];query=x.split()[-2]
        word=x.split('Object '+query+': ')[1].split('.')[0]
        assert word==gs[i//8][row['target']]
        if i<16*N:
            ctrl=d['ctrl'][4*i:4*i+4]
            assert word==ctrl[0]['text'].split()[-2]
            pos='first' if x.index(' '+word+'.')<x.index('Object ',1) else 'second'
            assert ctrl[2]['text'].split()[-3]==pos
            assert ctrl[1]['text'].split()[-2]==query
            assert len(ctrl[0]['ids'])==len(row['ids'])
    for j,(b,v) in enumerate([(t,cal['label'][:N]),(y,cal['label'][N:2*N])]):
        check('natural'+str(j),b['natural'],v[:,[0,1,4,5]].reshape(N,2,2,11),.005)
        check('mid'+str(j),b['grid'][:,:,:,2],b['mid'][:,:,None],.00001)
        check('norm'+str(j),b['lengths'],b['lengths'][...,:1],.005)
    check('donors',t['offsets'],y['offsets'],.005)
    check('native',y['natural'],y['native'][:,:,::-1],.005)
    cfg=read(MODELS[tag]/'config.json')
    v=cfg['hidden_size']//cfg['num_attention_heads']*cfg['num_key_value_heads']
    for j,h in enumerate(np.split(y['offsets'],[v,2*v],-1)):
        check('length'+str(j),np.linalg.norm(h.astype(float),axis=-1),y['lengths'][:,j,:,0],.005)
    i1,i2=np.triu_indices(11,1)
    def pairs(z):return z[...,i1].astype(float)-z[...,i2]
    def E(z):return float((z*z).sum())
    def fields(src):
        a,b,c=[pairs(src['grid'][:,:,:,j]) for j in [1,2,3]]
        g=c-a
        length=np.sqrt((g*g).sum(-1,keepdims=True)/11)
        return dict(direction=g/length,gain=length,curvature=(c-b-(b-a))*4,slope=g)
    A=fields(t);B=fields(y)
    for key,y0 in B.items():
        P0=pr[key] if key=='gain' else pairs(pr[key])
        for j,m in enumerate(methods):
            mat=pr['e0'][0] if j==0 else pr[m][1]
            vals=[]
            for h,G in enumerate(mat.astype(float)):
                C=np.ones((N+1,N+1))
                C[:-1,:-1]=G[:,:N]+np.eye(N)*.08
                C[-1,-1]=0
                rhs=A[key][:,h].reshape(N,-1)
                W=np.linalg.solve(C,np.vstack([rhs,np.zeros((1,rhs.shape[1]))]))
                pred=np.column_stack((G[:,N:].T,np.ones(N)))@W
                vals.append(pred.reshape(y0[:,h].shape))
            check('fit_'+key+m,np.stack(vals,1),P0[j],.0002)
            e=y0-P0[j]
            r=1-E(e-e.mean(0))/E(y0-y0.mean(0))
            check('R_'+key+m,r,z['prediction'][key][m]['R'][0],1.e-7)
    for k in ['donor','fixedQ','freeQ','noise','wrong','negative']:
        free=k=='freeQ'
        self0=pairs(y['freeSelf' if free else 'self'])[:,:,None]
        base=pairs(y['freeMid'] if free else y['mid'][:,:,None])[:,:,None]
        x=pairs(y['grid'][:,:,:,[1,3]])if k in ['donor','negative']else pairs(y[{'fixedQ':'fixQ','freeQ':'free'}.get(k,k)])
        if k=='negative':x=x[:,:,:,::-1]
        for key in ['raw','within']:
            def sum2(arr):return E(arr-arr.mean(0))if key=='within' else E(arr)
            check(k+'_'+key,1-sum2(x-self0)/(4*sum2(self0-base)),z['rescue'][k][key][0],1.e-7)
    result=dict(checks=err,run=read(f/'audit.json'),cal=read(a/'audit.json'))
    write(R/f'{tag}_audit.json',result)
    print(tag,'audit',len(err),max(err.values()),result['run'])
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:audit15(tag)
