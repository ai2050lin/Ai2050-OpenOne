"""P4778. Preregistered paired estimates and raw arm summaries. CPU only."""
from p4778_panel import *
import csv,json
run='P4778/'+sha(R/'seal.json')[:16]
rows=read(R/'rows.json');doc=read(R/'llama.json')
a=np.arange(len(rows))
slot,panel,mapping,mode,pos,topic,flip,rolepair=[np.array([r[k]for r in rows])for k in ('slot','panel','mapping','mode','pos','topic','flip','rolepair')]
idx=np.array([words.index(r['answer'])for r in rows]);tokens=np.array(doc['cols'])[:,0]
spec=read(M/'arms.json');arms=list(spec);j=arms.index
diag=R/'diagnostic'
def part(i):return (diag if i==1792 else M)/f'part{i}.npz'
windows=['mid','left','right','full']
names2=['letter','role']
weights={}
def ci(x,i,role=False):
    if not len(i):return [None,None,None]
    group=rolepair if role else slot
    v,inv=np.unique(group[i],return_inverse=True);n=len(v)
    if n not in weights:weights[n]=np.random.default_rng(4778).multinomial(n,np.full(n,1/n),5000)/n
    y=np.bincount(inv,weights=x[i])/np.bincount(inv)
    return [float(y.mean()),*np.percentile(weights[n]@y,[2.5,97.5]).tolist()]
def load_data():
    global files,ids,opts,m,err,hit,still,common,G,U,Z,S,applied,ent
    files=[np.load(part(i))for i in range(0,len(rows),256)]
    ids=join('ids')[:,:,0];opts=join('option')
    m=opts[a,:,idx]-opts[a,:,idx^1]
    hit=ids==tokens[idx,None];still=ids==ids[:,:1];err=abs(m-m[:,:1])
    common=hit[:,0].reshape(-1,2,2,2,2).all((1,3,4))[a//16,flip]
    G,U,Z,applied=[join(k,1).T.astype(float) for k in ['gate','up','before','applied']]
    S=G/(1+np.exp(-G))
    ent=join('enter17',1).transpose(1,0,2)
def join(k,axis=0):return np.concatenate([p[k]for p in files],axis=axis)
def net(i,b,k):
    return dict(saved=int((~still[i,b]&still[i,k]).sum()),lost=int((still[i,b]&~still[i,k]).sum()),correct=int(hit[i,k].sum()-hit[i,b].sum()))
def recovery(i,g,role=False):
    b=j(g);q=j(g+'GU')
    out=net(i,b,q)
    out['over']={key:ci(err[:,j(key)]-err[:,q],i,role)for key in [g,g+'equal',g+'wrong']+(['bothanti','bothother']if g=='both'else [])}
    out['passLocal']=bool(out['saved']>out['lost']and out['correct']>0 and min(out['over'][z][1]for z in [g,g+'equal',g+'wrong'])>0)
    out['branches']={k:ci(err[:,b]-err[:,j(g+k)],i,role) for k in ['G','U','GU','wrong','equal']+(['cross','crossBad']if g=='both'else [])}
    out['marginGain']=ci(m[:,q]-m[:,b],i,role)
    out['nonadd']=ci(m[:,q]-m[:,j(g+'G')]-m[:,j(g+'U')]+m[:,b],i,role)
    return out
def blocks(i,g,role=False):
    b=j(g);p=j(g+'ctl' if g!='zero'else 'zeroCtl')
    x=ci(m[:,0]-m[:,b],i,role);y=ci(m[:,p]-m[:,b],i,role)
    out=dict(loss=x,excess=y,netLoss=int(hit[i,0].sum()-hit[i,b].sum()))
    out['specific']=bool(x[1]>0 and y[1]>0 and out['netLoss']>0)
    if g=='zero':return out
    for k,v in [('G',G),('S',S),('U',U),('Z',Z)]:
        r=abs(v[:,b]-v[:,0]);h=abs(v[:,p]-v[:,0])
        out[k]=dict(abs=ci(r,i,role),peer=ci(h,i,role),excess=ci(r-h,i,role),signFlips=int(((v[i,b]>0)!=(v[i,0]>0)).sum()))
    # Damage, not recovery: contributions based at the clean working point.
    ds=S[:,b]-S[:,0];du=U[:,b]-U[:,0]
    out['algebra']={k:ci(abs(x),i,role)for k,x in [('S',ds*U[:,0]),('U',du*S[:,0]),('cross',ds*du)]}
    return out
def window(i,role=False):
    v={k:m[:,j(k+'01')]-m[:,j(k+'10')] for k in windows}
    return {k:ci(z,i,role)for k,z in dict(**v,add14=v['left']-v['mid'],add19=v['right']-v['mid'],rightVsLeft=v['right']-v['left'],
            interaction=v['full']-v['right']-v['left']+v['mid'],total=v['full']-v['mid']).items()}
def via(i):
    out={};self=j('15to17self');peer=j('15to17peer');b=j('15')
    y=np.linalg.norm(ent-ent[:,:1],axis=-1)
    out['h17Shift']=ci(y[:,b],i);out['h17Excess']=ci(y[:,b]-y[:,j('15ctl')],i)
    for key,v in [('gate',G),('up',U),('z',Z),('m',m)]:
        r=abs(v-v[:,:1])
        out[key]=dict(self=ci(r[:,self],i),damage=ci(r[:,b],i),gain=ci(r[:,b]-r[:,self],i),overPeer=ci(r[:,peer]-r[:,self],i))
    return out

def assess(i):
    out=dict(n=len(i),clusters=len(set(slot[i])))
    if not len(i):return out
    pairs=i[pos[i]==0]
    out['double']=[int((hit[q,0]&hit[q^1,0]).sum())for q in (pairs[mapping[pairs]==0],pairs[mapping[pairs]==1])]
    out['eligible']=bool(min(out['double'])>len(pairs)/4)
    out['arms']={k:dict(ok=int(hit[i,h].sum()),margin=ci(m[:,h],i),error=ci(err[:,h],i),changed=int((~still[i,h]).sum()),
        moves=net(i,0,h),absZ=ci(abs(applied[:,h]-Z[:,0]),i))for h,k in enumerate(arms)}
    out['block']={g:blocks(i,g)for g in ('15','17','both','zero')}
    out['restore']={g:recovery(i,g)for g in ('15','17','both')}
    out['via']=via(i);out['window']=window(i)
    out['roles']=dict(block=blocks(i,'both',True),restore=recovery(i,'both',True),window=window(i,True))
    out['map']=[window(i[mapping[i]==q])for q in (0,1)]
    out['nonaddLoss']=ci(m[:,j('15')]+m[:,j('17')]-m[:,0]-m[:,j('both')],i)
    return out
def cases():
    top=join('ids');lv=join('logits')
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    def decode(i):return tk.decode([int(i)],skip_special_tokens=False)
    with (R/'case_results.jsonl').open('w',encoding='utf8')as out:
        for i,r in enumerate(rows):
            acts={}
            for p,key in enumerate(arms):
                acts[key]=dict(winner=decode(ids[i,p]),ok=bool(hit[i,p]),top3=top[i,p].tolist(),
                  logits=lv[i,p].tolist(),goal=float(opts[i,p,idx[i]]),other=float(opts[i,p,idx[i]^1]),margin=float(m[i,p]),
                  gate=G[i,p],up=U[i,p],before=Z[i,p],written=applied[i,p])
            out.write(json.dumps(dict(**r,tokens=doc['seq'][i],acts=acts),ensure_ascii=False)+'\n')
        d=read(C/'llama.json');b=np.load(C/'main/scores.npz')
        for i,r in enumerate(read(C/'rows.json')):
            q=words.index(r['answer'])
            out.write(json.dumps(dict(**r,tokens=d['seq'][i],top3=b['ids'][i].tolist(),logits=b['logits'][i].tolist(),
                    winner=decode(b['ids'][i,0]),ok=bool(b['ids'][i,0]==tokens[q]),margin=float(b['option'][i,q]-b['option'][i,q^1])),ensure_ascii=False)+'\n')
def stats():
    assert (diag/'done.json').exists()
    load_data();out={}
    for tag in ['new','old']:
        out[tag]={}
        for h,k in enumerate(names2):
            i=a[(mode==h)&(panel==tag)]
            out[tag][k]=dict(all=assess(i),common=assess(i[common[i]]))
    write(R/'conclusion.json',dict(run=run,center='skipped',results=out,commonRows=a[common].tolist(),pilot=read(R/'choice.json')))
    cases()
if __name__=='__main__':stats()
