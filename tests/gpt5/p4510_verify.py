"""P4510 local integrity checks. Independent formula path for headline effects and cases."""
from p4510_prediction import *
from p4510_profile import *
from p4496_verify import color
import json
def reductions():
    stats=read(SD/'conclusion.json');matched=read(MB/'local'/'conclusion.json')
    cons=read(BASE10/'consistency'/'local'/'conclusion.json')
    profile=read(PR/'local'/'conclusion.json')['sites']
    raw=np.load(D10/'scores.npz');raw2=np.load(DB/'scores.npz')
    count=0
    for mode in ['native','tail32']:
        a=color(raw[mode]);b2=color(raw2[mode])
        for j,fr in enumerate(FRAMES):
            for kind in ['single','double']:
                def transform(z):
                    v=z[680*j:680*(j+1)]
                    if kind=='single':return v
                    x=v.reshape(85,2,2,2,*v.shape[1:])
                    return x[:,0,0]+x[:,1,1]-x[:,0,1]-x[:,1,0]
                for h,way in enumerate(['copy','restore']):
                    k='_'.join([mode,fr,kind,way])
                    sa=stats['effects'][k];sb=matched['effects'][k]
                    def row(X,i):return transform(X[:,i+h]-X[:,h])
                    def check(y,x,r,ctrl=False):
                        nonlocal count
                        eq(score0(y,x),r['simple' if ctrl else 'R'][0]);count+=1
                    check(transform(a[:,1-h]-a[:,h]),row(a,2),sa['ten_all_T'])
                    for i in (4,6,8,10,12,14,16,18,20):check(row(a,2),row(a,i),sa['ten_'+ARMS[i][:-5]+'_all'])
                    check(row(a,22),row(a,24),sa['ten_up_gate'])
                    check(row(a,22),row(a,26),sa['ten_up_gate'],True)
                    for name,i in [('static',4),('energy',8),('roll',10)]:
                        check(row(b2,2),row(b2,6),sb['ten_weighted_'+name])
                        check(row(b2,2),row(b2,i),sb['ten_weighted_'+name],True)
                    for i,g in [(30,28),(30,26),(22,24)]:
                        z=sb['ten_'+NAMESB[i][:-5]+'_'+NAMESB[g][:-5]]
                        check(row(b2,16),row(b2,i),z);check(row(b2,16),row(b2,g),z,True)
        for part,off in [('flower',0),('fruit',4)]:
            i=np.arange(0,680,8)+off
            y=a[:,1]-a[:,0]
            v=[y[i+h]-y[i+h+2] for h in [0,1,680,681]]
            s=cons[mode+'_ten_heads_'+part+'_all']
            for ix,key in [(1,'name'),(2,'frame')]:
                eq(1-sum(np.sum((x-v[j^ix])**2) for j,x in enumerate(v))/(2*sum(np.sum(x*x) for x in v)),s[key][0]);count+=1
    for rx,rep,names in [(raw,stats,ARMS),(raw2,matched,NAMESB)]:
        f,g=[rx[k][:,:,:11].argmax(2) for k in ['native','tail32']]
        changed=(f[:,0]!=f[:,1])&(f[:,0]==g[:,0])&(f[:,1]==g[:,1])
        need(changed.sum()==rep['top']['events']==88,'events')
        for j in range(2,32,2):
            i=names[j][:-5]
            good=changed&(f[:,j]==g[:,j])&(f[:,j+1]==g[:,j+1])&(f[:,j]==f[:,1])&(f[:,j+1]==f[:,0])
            need(good.sum()==rep['top']['effects'][i]['both'],'both '+i);count+=1
    for l in [0,11,19,27,31,40]:
        x=load_trace(l)
        for site,z in x.items():
            for off,part in [(0,'flower'),(4,'fruit')]:
                p=profile[f'{site}_{l}_{part}']
                i=np.arange(0,N,8)+off
                v=f64(z[i]).astype(float)-f64(z[i+2]).astype(float)
                u=f64(z[i+1]).astype(float)-f64(z[i+3]).astype(float)
                if p['defined']:eq(1-((v-u)**2).sum()/((v*v).sum()+(u*u).sum()),p['name'][0])
                else:need(np.all(u==0) and np.all(v==0),'undefined')
                count+=1
    return count
def examples(q):
    table=testrows(q);rows={}
    scores=np.load(DB/'scores.npz')
    for i in [84,85,86,87,764,765,766,767,1103,841]:
        r=table[i]
        a=dict(noun=r['noun'],family=r['family'],text=r['text'],peer=table[i^2]['noun'],case=r['case_id'],
            reference=r['gold'],alias=table[i^1]['noun'])
        for mode in ['native','tail32']:
            x=scores[mode][i,:,:11]
            a[mode]=dict(first=[q['design']['colors'][v] for v in x.argmax(1)],scores=x.tolist())
        rows[str(i)]=a
    return dict(colors=q['design']['colors'],arms=NAMESB,examples=rows)
@threadpool_limits.wrap(limits=3)
def main():
    p,q=preflight()
    print(parent.now(),'input',flush=True)
    ix=verify10(p);ib=verifyb(p);it=verifyt(p)
    for l in [31,32,33]:
        need(np.array_equal(np.load(DB/f'ids{l}.npy'),selection(q,l)),'selection')
    r=np.load(D10/'forecast.npz')
    for k,v in forecast(D10,read(HERE.parent.parent/'models'/'hf'/q['snapshot']['model']/'config.json')['rms_norm_eps']).items():
        need(np.array_equal(r[k],v),'forecast')
    counts=reductions();roots={}
    files={f.name:file_sha(f) for f in sorted(HERE.glob('p4510_*.py'))}
    for name in ('field','scores','aliases','matched','comparison','prediction','consistency','trace','profile'):
        root=BASE10/name;d=root/'local'
        plan=read(root/'offline_plan.json');index=read(d/'index.json')
        need(plan['receipt'] is None and digest(plan)==index['plan']==file_sha(root/'offline_plan.json') and
            index['state']=='completed' and index['files']==src.inventory(d),'index '+name)
        if name not in ('field','matched','trace'):
            need(plan['entry']==files['p4510_'+name+'.py'] and plan['scorer']==files['p4510_scores.py'],'code '+name)
        else:
            need(read(d/'runtime.json')['offline'] and read(d/'runtime.json')['plan']==index['plan'],'runtime')
        roots[name]=dict(index=file_sha(d/'index.json'),plan=index['plan'],start=index['start'],end=index['end'])
        if (root/'protocol.json').exists():roots[name]['protocol']=file_sha(root/'protocol.json')
    example=BASE10/'examples.json'
    if not example.exists():save(example,examples(q))
    need(read(example)==examples(q),'examples')
    report=dict(phase=4510,scope=SCOPE10,receipt=None,prior=REF9,stages=roots,code=files,checks=counts,
         examples=file_sha(example),field=ix['anchors'],matched=ib['anchors'],trace=it['state'])
    path=BASE10/'audit.json'
    if not path.exists():save(path,report)
    need(read(path)==report,'audit')
    print(parent.now(),counts,file_sha(path))
if __name__=='__main__':main()
