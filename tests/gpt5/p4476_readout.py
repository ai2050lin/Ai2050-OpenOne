"""P4476 direct output-column test from frozen state files. No additional model execution."""
import p4476_causal as c
from p4476_causal import (fc,nat,p,BASE,need,read,save,check_write,file_sha,digest,HUES,src,execute,logger,
   parent,validate_plan,HERE,lines,b,np,threadpool_limits,floats,make,loss,center,ARMS)
ROOT=BASE/'readout';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='7fad49c5512007d3b20d17747342966ee75e688e484fedb8033ca430bebc16eb'
RULE=('Post-hoc specificity of the observed Z swap. Use natural final residual plus exact U9998 z change times '
 'down column, assuming unchanged future residual writes, vs actual intervened last35 minus natural last35 '
 'vs final residual itself. Re-read saved RMS gamma and 48 output rows with FP64 RMS and LSE, no model '
 'forward. Require final continuous delta R>.95 vs observed BF16 score changes for meaningful readout. Compare '
 'direct to rolled-by-1 equal length down, old global one-dimensional fitted Z, projection of old predictions '
 'onto white vs mean others, full projection onto remaining directions, residual gain and slope. Report normalized '
 'decomposition per dyad, relative projection of direct and remaining writes, actual GPU 11-group winner. '
 'Primary diff: R>.50 zero reference and lower>0 and >=.05 gain over old white-only. Test whether white '
 'alone suffices to within .05 R. No claim of upper bound, learned location or new blind data. 4000 genus '
 'resamples seed4475. CPU disk1GiB RAM5GiB 900s.')
def design():
    q=fc.data()
    return make(__file__,'readout','P4476 单列下投影能否解释 9998 干预后的 11 色响应',
        '冻结后续残差写入，只用第 9998 列和输出行可解释一半以上真实分数变化。',
        '在自然末态加理论写入或实测块末差，分别同冻结旧预测、单调白色、列错位和末态读回对照。',RULE,q,
        dict(ref=REF,seed=4475),['p4476_natural.py','p4476_forecast.py','p4476_cuda.py','p4476_causal.py'],False,
        [34,35,40],'Saved activations and output parameter slices only.')
def prior():
    need(file_sha(c.D/'index.json')==REF,'parent');b.prior(c);b.prior(fc)
    snap=fc.data()['snapshot']['hashes']
    for k in ['model.safetensors.index.json','config.json','model-00008-of-00008.safetensors']:
        need(file_sha(parent.MDL/k)==snap[k],'shard '+k)
def project_white(x):
    d=np.eye(11)[9]-1/11
    return (x@d)[:,None]*d/(d@d)
def parameters(q):
    from safetensors import safe_open
    names=['model.norm.weight','lm_head.weight']
    index=read(parent.MDL/'model.safetensors.index.json')['weight_map']
    path='model-00008-of-00008.safetensors'
    need(all(index[k]==path for k in names),'readout path')
    tokens=sum(q['design']['choices'],[])
    with safe_open(parent.MDL/path,framework='pt',device='cpu') as f:
        g=f.get_tensor(names[0]).double().numpy()
        rows=f.get_slice(names[1])
        w=np.vstack([rows[i:i+1].double().numpy() for i in tokens])
    return g,w
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('start',0,6)
    gamma,W=parameters(q);eps=read(parent.MDL/'config.json')['rms_norm_eps']
    split=np.cumsum([len(cols) for cols in q['design']['choices']])[:-1]
    def lens(h):
        raw=(h/np.sqrt((h*h).mean(1,keepdims=True)+eps)*gamma)@W.T
        return center(np.stack([np.logaddexp.reduce(v,axis=1) for v in np.split(raw,split,axis=1)],1))
    z=floats(np.load(c.D/'block34.npz')['z'][:,0]).astype(float)
    down=floats(np.load(c.D/'mlp34.npz')['down']).astype(float)
    dz=z[np.arange(len(z))^1]-z
    zarm=ARMS.index('Z')
    x=np.load(c.D/'last40.npy',mmap_mode='r');y=np.load(c.D/'last35.npy',mmap_mode='r')
    a=floats(x[:,0]).astype(float);after=floats(x[:,zarm]).astype(float)
    post=floats(y[:,zarm]).astype(float)-floats(y[:,0]).astype(float)
    base=lens(a);direct=dz[:,None]*down
    out={}
    np.savez(D/'parameters.npz',gamma=gamma,rows=W,down=down,tokens=sum(q['design']['choices'],[]),eps=eps)
    log('parameters',1,6)
    for j,(name,v) in enumerate([('column',a+direct),('roll',a+np.roll(direct,1,axis=1)),('post',a+post),('final',after)]):
        out[name]=lens(v)-base;log(name,2+j,6)
    u=np.load(fc.D/'before.npz')['Z']
    out['old']=np.repeat(u,2,axis=0)*np.where(np.arange(len(z))[:,None]%2, -1.,1.)
    out['white']=project_white(out['old']);out['column_white']=project_white(out['column'])
    out['rest']=out['old']-out['white']
    out['post_error_sq']=((direct-post)**2).sum(1);out['direct_sq']=(direct**2).sum(1)
    out['dz']=dz;np.savez(D/'predictions.npz',**out)
    log('done',6,6)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];v=dict(np.load(D/'predictions.npz'))
    raw=center(np.load(c.D/'scores.npy'))
    y=raw[:,ARMS.index('Z')]-raw[:,0];report={};stats=[];tab=[]
    for group,mask in fc.masks(rows).items():
        take=np.repeat(mask,8)
        def pick(x):return x[take].reshape(-1,8,11)
        actual=pick(y)
        total=report[group]=dict(n=int(take.sum()),relative_post_error=float(np.sqrt(v['post_error_sq'][take].sum()/v['direct_sq'][take].sum())))
        for tag,pred in v.items():
            if pred.ndim==1:continue
            r=total[tag]=loss(actual,pick(pred),pick(v['white']))
            r['projection']=c.fit_stat(actual,pick(pred))
            r['same_choice']=int(((raw[:,0]+pred).argmax(1)==raw[:,ARMS.index('Z')].argmax(1))[take].sum())
            stats.append(dict(group=group,method=tag,n=total['n'],R=r['R'][0],low=r['R'][1],high=r['R'][2],
                 slope=r['projection'][0],gain_over_white=r['gain'][0],winner=r['same_choice']))
        total['valid']=bool(total['final']['R'][0]>.95)
        r=total['column']
        total['passed']=bool(total['valid'] and r['R'][0]>.5 and r['R'][1]>0 and r['gain'][0]>=.05)
    for i,r in enumerate(rows):
        tab.append(dict(case_id=r['case_id'],name=r['noun'],field=r['field'],dz=float(v['dz'][i]),
            white_change=float(y[i,9]),direct=float(v['column'][i,9]),old=float(v['old'][i,9]),final=float(v['final'][i,9])))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
