"""Independent indexing and projection arithmetic; on-machine technical verification only."""
import p4473_verify as audit,p4484_transfer as tr
import p4484_map as m,p4484_align as a,p4484_prefix as pr,p4484_route as rt,p4484_pad as pd
from p4484_map import (np,need,read,save,file_sha,digest,src,lines,BASE,HERE,check_write,f64,flow)
def fail(module):
    d=module.D;ix=read(d/'index.json');p=read(module.PF)
    need(ix['state']=='failed' and ix['files']==src.inventory(d) and ix['run_id'] is None,'failed')
    need(digest(module.design()[0])==digest(read(module.ROOT/'plan.json'))==p['plan_sha256'],'plan')
    return dict(state='failed',start=ix['start'],end=ix['end'],preflight=p['preflight_id'],receipt=file_sha(module.PF),
        index=file_sha(d/'index.json'),matches=len(p['matches']),historical=len(p['historical_matches']),
        bytes=sum(v.stat().st_size for v in module.ROOT.rglob('*') if v.is_file()))
def independent():
    v,f=m.layout();need(not set(f[:47])&set(f[47:]),'isolation')
    a.prior()
    with a.routes() as checks:
        for l in range(41):m.record(m.source(),l)
    need(checks==read(a.D/'parity.json'),'controls')
    c=np.load(a.D/'map.npz')['curves'][:,0,2]
    t=np.array([np.mean(c[l-1:l+2]) for l in range(1,40)])
    need(1+min(np.flatnonzero(t>=max(t)-.02))==pr.K and
        np.argmax([c[l+3]-c[l] for l in range(pr.K-2)])==rt.EARLY[0],'window')
    q=read(pr.D/'questions.json');names=lines(pr.D)
    split=[z for z in q['cases'] if z['stage']=='main']
    for j in range(680):
        need(names[j]['noun']==split[j]['noun'] and names[j]['field']==split[j]['field'],'join')
    raw=np.load(pr.D/'main_raw.npz')['scores']
    pick=audit.decisions(raw.reshape(4,680,-1),q)
    need(pick.T.tolist()==[v['choices'] for v in names],'main')
    x=np.load(rt.D/'scores.npy');alt=audit.decisions(x,q)
    need(alt.tolist()==[v['color'] for v in lines(rt.D)],'interventions')
    y=x[:,:,:11].astype(float);y-=y.mean(2,keepdims=True)
    i=np.arange(0,680,4)[:,None]+np.array([0,1])
    d=(y[i]-y[i+2]).transpose(2,0,1,3).reshape(len(rt.ARMS),-1)
    ref=read(rt.D/'conclusion.json')['color'];g=rt.loc('target')
    base=d[0];del0=base-d[g]
    projection=lambda x,y:float(np.sum(x*y)/np.sum(y**2))
    same=lambda a0,b0:need(abs(a0-b0)<1e-10,'contrast')
    same(projection(del0,base),ref['target']['loss'][0])
    same(1-projection(d[2]-d[rt.loc('target','off')],del0),ref['target']['interaction'][0])
    for k in rt.OPS:
        same(projection(d[rt.loc('target',k)]-d[g],del0),ref['target']['restore'][k][0])
    # reconstruct normalized per-species differences in source and target and directly solve with a kernel matrix
    pairs=lines(pd.D)
    need(len(pairs)==528,'cut size')
    act=f64(np.load(pd.D/'aligned.npy'));T=m.targets()['color'][:94].reshape(94,-1)
    Z=act[0::4]-act[2::4];V=act[1::4]-act[3::4]
    A=np.stack([Z,V],1).reshape(264,-1);A/=np.linalg.norm(A,axis=1,keepdims=True)
    gram=A@A.T
    yhat=gram[94:,:94]@np.linalg.solve(gram[:94,:94]+.25*np.eye(94),T)
    task=raw[:680,:11].astype(float);task-=task.mean(1,keepdims=True)
    M=(np.arange(85)*4)[:,None]+[0,1]
    dx=np.stack([task[(M+p).flatten()]-task[(M+p+2).flatten()] for p in (0,340)],1).reshape(170,22)
    R=1-np.sum((dx-yhat)**2)/np.sum(dx*dx)
    same(R,read(pd.D/'conclusion.json')['R'][0])
    return dict(families=[len(set(s)) for s in [f[:47],f[47:]]],headers=int(pick.size),route=int(alt.size),
        forecast=float(R),negative_checks=len(checks))

def main():
    check_write(BASE,2**20)
    stats={}
    for mod in [m,a,pr,rt,pd,tr]:
        stats[mod.ROOT.name]=fail(mod) if mod==m else audit.stage(mod)
        need(all(t['reasons']==['shared_domain'] for t in read(mod.PF)['matches']),'same key')
        if mod==m:
            need('PN causal 2' in read(m.D/'index.json')['error'],'failure')
            continue
        _,q,s=mod.design()
        rep,tab,summary=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'replay '+mod.ROOT.name)
        if summary:src.write_csv(mod.D/'pairs.csv',summary)
    for h,j in zip(['map','align','prefix','route','pad'],['align','prefix','route','pad','transfer']):
        need(stats[h]['end']<stats[j]['start'],'order')
    out=dict(stages=stats,code=file_sha(HERE/'p4484_verify.py'),previous=m.REF,
        bytes=sum(v['bytes'] for v in stats.values()),audit=independent())
    path=BASE/'verification.json'
    if not path.exists():save(path,out)
    need(read(path)==out,'complete')
    print('verified',file_sha(path))
if __name__=='__main__':main()
