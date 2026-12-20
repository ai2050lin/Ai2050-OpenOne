"""Local replay only. Independently check full key competition, counterfactual pins and predictions."""
from p4499_base import *
import p4499_field as cap,p4499_route as route,p4499_causal as ca,p4499_early as early
import p4499_scale as scale,p4499_chain as chain,p4499_frame as frame,p4473_verify as audit
from p4496_verify import eq,score0,panels,color,restore

def bigrestore():
    result=audit.stage(cap)
    plan,q,s=cap.design()
    need(read(cap.D/'selection.json')==s and s['budget_mib']==192,'storage')
    info=read(cap.D/'runtime.json')
    need(info['plan']==file_sha(cap.ROOT/'plan.json') and info['receipt']==result['receipt'] and
         result['bytes']<192*2**20 and info['reserve_mib']==192,'receipt')
    report,tab,summary=cap.score(q,s,False)
    need(report==read(cap.D/'conclusion.json') and tab==lines(cap.D),'replay')
    src.write_csv(cap.D/'cases.csv',tab);src.write_csv(cap.D/'pairs.csv',summary)
    return result

def keys(q):
    rows=lines(route.D);amount=0
    sel,out,n=masks99(q)
    for l in HEAD:
        saved=np.load(rec.D/f'head{l}.npz')
        query=f64(saved['q'][DEV:,0])
        K=f64(np.load(cap.D/f'keys{l}.npy'))
        tok=np.arange(10)<sel.sum(1)[:,None]
        need(np.array_equal(K[sel],f64(saved['k'][DEV:])[tok]),'K')
        other=np.arange(N)^4
        def proj(query):
            x=(K@query[:,:,None])[:,:,0]/np.sqrt(128.)
            x=np.exp(x-np.max(x,1,keepdims=True))
            a=(x*sel).sum(1);b=(x*out).sum(1)
            return {'m':a/(a+b),'odds':np.log(a/b)}
        actual,crossed=proj(query),proj(query[other])
        need(np.max(abs(actual['m']-saved['mass'][DEV:,0]))<1.e-5,'full')
        actual['m']=saved['mass'][DEV:,0].astype(float)
        for k in ['m','odds']:
            y,v=actual[k],crossed[k]
            parts=np.flatnonzero(np.arange(N)//4%2==0)
            t=parts^4
            query=.5*(y[parts]-v[parts]+v[t]-y[t])
            mat=np.array([[u['delta'],u['query'],u['outside']] for u in rows if u['metric']==k and u['head']==l])
            eq(mat,np.stack([y[parts]-y[t],query,y[parts]-y[t]-query],1))
            amount+=mat.size
    return amount
def effects():
    z=np.load(ca.D/'scores.npz')
    a=np.concatenate([f64(np.load(ca.D/f'pin{l}.npy')) for l in HEAD],2)
    rep=read(ca.D/'conclusion.json');sc=read(scale.D/'conclusion.json');count=0
    for mode,v in [('head',a),('native',color(z['native'])),('tail32',color(z['tail32']))]:
        for fr,name,fn in panels():
            def val(key):return fn(v[:,ca.idx(key)])
            tag=mode+'_'+fr+'_'+name
            y=val('opposite')-val('own');x=.5*(y+val('q')-val('k'))
            p=np.sum(x*y)/np.sum(y*y)
            eq(p,rep[tag]['query']['projection'][0]);count+=1
            for k in ['q','k','q28','q30','k28','k30','removeQ','removeK','restoreQ','restoreK','rollRQ','rollAQ']:
                delta=val('opposite')-val(k) if k.startswith(('restore','rollA')) else val(k)-val('own')
                label={'q':'rawQ','k':'rawK','removeQ':'remove','restoreQ':'restore','rollRQ':'rollR','rollAQ':'rollA'}.get(k,k)
                eq(score0(y,delta),rep[tag][label]['R'][0]);count+=1
            if mode=='head':continue
            full=val('base')-val('own')
            sr=sc[tag.replace('interaction','double')]
            for k,r in [('swap',y),('query',x),('outside',y-x)]:
                eq([np.sum(r*r)/np.sum(full*full),np.sum(r*full)/np.sum(full*full)],[sr[k]['energy'][0],sr[k]['proj'][0]])
                count+=2
    for j,fr in enumerate(FRAMES):
        tops=np.argmax(z['native'][680*j:680*(j+1),:,:11],axis=2)
        for k,value in sc[fr].items():
            l,r=k.split('_')
            eq(np.sum(tops[:,ca.idx(l)]!=tops[:,ca.idx(r)]),value['n']);count+=1
    return count
def predict():
    count=0
    for mod in [early,chain,frame]:
        rep=read(mod.D/'conclusion.json')
        rows=lines(mod.D)
        for tag,v in rep.items():
            block=[u for u in rows if u['case'].rsplit('_',1)[0]==tag]
            need(len(block)==85,'genera')
            den=sum(u['zero']**2 for u in block)
            for key in block[0]:
                if key in ('case','genus','family','zero'):continue
                eq(1-sum(u[key]**2 for u in block)/den,v[key]['R'][0]);count+=1
    return count
def main():
    wide.disk(BASE);print(parent.now(),'inputs',flush=True)
    prior99();stages=dict(field=bigrestore())
    for mod,base in [(route,cap),(ca,route),(early,route),(chain,early),(scale,ca),(frame,chain)]:
        v=restore(mod);stages[mod.ROOT.name]=v
        u=stages[base.ROOT.name]
        need(u['index']==mod.PAR and u['end']<=v['start'],'order')
    need(stages['field']['end']<=stages['causal']['start'],'GPU')
    with threadpool_limits(limits=2):
        counts=dict(keys=keys(cap.design()[1]),effects=effects(),predictions=predict())
    out=dict(script=file_sha(HERE/'p4499_verify.py'),stages=stages,counts=counts,previous=REF99,
        bytes=sum(v['bytes'] for v in stages.values()),scope='same node only, no registration or upload')
    dest=BASE/'audit.json'
    if not dest.exists():save(dest,out)
    need(read(dest)==out,'manifest')
    print(parent.now(),counts,out['bytes'],file_sha(dest))
if __name__=='__main__':main()
