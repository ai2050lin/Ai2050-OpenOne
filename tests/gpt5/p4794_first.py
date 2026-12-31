from p4794_panel import *
from p4793_lock import weight
def verified(stage):
    p=R/stage
    for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    return read(p/'outputs.json')
def group(b):
    fit=[x for x in b if x['at']>=0 and x['role']=='fit']
    ii=[x['seq']for x in fit];target=[x['tokens'][x['at']]for x in fit]
    y=weight('lm_head.weight',target)
    scores={};groups={}
    for j in [36,38]:
        g={}
        w=weight(f'model.layers.{j}.mlp.down_proj.weight')
        z=np.load(R/'base'/f'nodes{j}.npz')['z'][ii]
        rms=(z**2).mean(0)**.5*np.linalg.norm(w,axis=0)
        for key in labels:
            yes=np.array([x['detail']==key for x in fit])
            if len({x['name'] for x in fit if x['detail']==key})<2:continue
            dz=z[yes].mean(0)-z[~yes].mean(0)
            proj=(y[yes].mean(0)-y[~yes].mean(0))@w
            score=proj*dz;units=np.argsort(-score)[:32].tolist()
            assert score[units[-1]]>0
            scores[str(j)+key]=np.stack([dz,proj,score,rms])
            g[key]=dict(units=units,fit=np.array(ii)[yes].tolist(),score=score[units].tolist())
        used={k for x in g.values()for k in x['units']}
        for key,h in g.items():
            ctrl=[]
            for n in h['units']:
                ctrl.append(next(int(k)for k in np.argsort(abs(rms-rms[n])) if k not in used and k not in ctrl))
            h['ctrl']=ctrl;h['wrong']=list(g)[(list(g).index(key)+1)%len(g)]
        if j==36:
            for k,h in read(old/'test.json')['groups'].items():
                g['old_'+k]=dict(units=h['units'],ctrl=h['ctrl'])
        groups[str(j)]=g
    np.savez(R/'rank.npz',**scores)
    write(R/'groups.json',groups)
    return groups
def token(r):return r['tokens'][r['at']]
def sources(x,b):
    pool=[r for r in b if r['role']=='donor'and r['at']>=0 and r['name']!=x['name']]
    def priority(r):return (r['form']!=x['form'],bool(set(r['name'].split())&set(x['name'].split())),abs(x['at']-r['at']),r['seq'])
    out={}
    for r in sorted(pool,key=priority):
        same=r['detail']==x['detail'];word=token(r)==token(x)
        if same:
            out.setdefault('s'if word else 'v',r['seq'])
            if word and x['qualifier']and r['qualifier']and not set(r['fine'].lower().split())&set(x['fine'].lower().split()):out.setdefault('f',r['seq'])
        else:out.setdefault('o',r['seq'])
    return out
def make():
    verify(R/'seal.json');verify(R/'retry.json');check_write(R,8<<30)
    assert not(R/'firstlock.json').exists()
    b=verified('base');groups=group(b);doc=read(R/'panel.json')
    print('fit',list(groups['38']),'valid',collections.Counter(x['role']for x in b if x['at']>=0))
    rows=[];seq=[]
    for start in range(0,len(b),4):
        candidates=[x for x in b[start:start+4] if x['role']=='test'and x['at']>=0 and x['detail']in groups['38']]
        if not candidates:continue
        # First eligible form and the strongest alternate expression. All choices use clean behavior only.
        first=candidates[0]
        candidates=candidates[:1]+sorted(candidates[1:],key=lambda x:(token(x)==token(first),x['term']==first['term'],x['form']))[:1]
        for x in candidates:
            srcs=sources(x,b)
            ops=dict(natural='nn',off36='zn',off38='nz',both='zz',equal='cc',wrong='xx')
            for k in srcs:ops[dict(s='same',v='vary',o='other',f='differentFact')[k]]=k+k
            data={k:x[k]for k in ['name','detail','prompt','form','echo','legacy','term','at','qualifier','fine']}
            i=x['seq'];hist=x['tokens'][:x['at']];prefix=doc['seq'][i]+hist
            seq.append(prefix)
            rows.append(dict(**data,id=i,history=hist,earlier=len(prefix)-1,target=token(x),expected=x['tokens'][x['at']:],sources=srcs,arms={k:['nn',v]for k,v in ops.items()}))
    write(R/'first.json',dict(model=describe('glm'),seq=seq,rows=rows))
    print(len(rows),sum(len(x['arms'])for x in rows),collections.Counter(k for x in rows for k in x['sources']),sum(not x['echo']and x['form']==0 for x in rows))
    write(R/'firstlock.json',links([R/'base/done.json',R/'retry.json',R/'groups.json',R/'first.json',R/'rank.npz',R/'extension.md',src/'p4794_first.py',src/'p4794_run.py',src/'p4793_lock.py']))
if __name__=='__main__':make()
