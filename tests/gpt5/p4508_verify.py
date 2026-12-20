"""Local consolidation, P4508. Reuse supplementary checks and retain failure provenance."""
from p4508_local import *
from collections import Counter
from p4496_verify import eq,score0
def checked(name):
    root=OUT/name;d=root/'local';ix=read(d/'index.json')
    need(ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json') and ix['files']==src.inventory(d),name)
    return file_sha(d/'index.json')
def check_failure():
    old=OUT/'contrast';p=old/'local'/'estimates.npz';r=OUT/'direct'/'local'/'estimates.npz'
    record=read(old/'local'/'index.json');a=read(old/'offline_plan.json');b0=read(OUT/'direct'/'offline_plan.json')
    need(record['state']=='failed' and record['plan']==digest(a) and record['files']['output.log']==file_sha(p.parent/'output.log'),'failure')
    need(record['files'][p.name]==file_sha(r),'estimator retry')
    need(a.pop('code')!=b0.pop('code') and a==b0,'plan invariant')
    archive=dict(retire=str(p.relative_to(OUT)),identical_to=str(r.relative_to(OUT)),sha256=file_sha(r),bytes=r.stat().st_size)
    if p.exists():need(file_sha(p)==archive['sha256'],'duplicate')
    if not (old/'cleanup.json').exists():
        need(p.exists(),'missing duplicate');save(old/'cleanup.json',archive)
    need(archive==read(old/'cleanup.json'),'cleanup record')
    return file_sha(old/'local'/'index.json')
def sanity(q):
    a=np.load(probe.D/'scores.npz');u=np.load(probe.D/'unit.npy');fp=np.load(probe.D/'swap.npz')['fp']
    items=testrows(q);stable=jt.rowsets(q);ref=np.array([r['gold'] for r in items[:680:8]])
    need(all(x['gold']==ref[i%680//8] for i,x in enumerate(items) if i%8<4),'reference consistency')
    idx=np.arange(N);pair=idx%680//8;fl=(idx%8<4);labels=q['design']['colors']
    top=read(OUT/'cube/local/conclusion.json')['top']
    counts=read(probe.D/'conclusion.json')['top']
    byGroup={};examples={};sets=[]
    for bg,off in [('original',0),('peerE',16)]:
        raw=[a[s][:,off:off+16,:11].astype(float) for s in ('native','tail32')]
        w,x=[r.argmax(2) for r in raw]
        repeated=(w[:,0]!=w[:,1])&(w[:,0]==x[:,0])&(w[:,1]==x[:,1])
        success=repeated&(w[:,4]==w[:,1])&(w[:,5]==w[:,0])&(x[:,4]==x[:,1])&(x[:,5]==x[:,0])
        white=(w[:,0]==9)|(w[:,1]==9)
        need(repeated.sum()==top[bg]['all']['changes'] and success.sum()==counts[bg]['repeated']['unit']['both'],'selection')
        sets.append(set(np.flatnonzero(success).tolist()))
        byGroup[bg]=dict(changed=int(repeated.sum()),hit=int(success.sum()),involving_white=int((repeated&white).sum()),
            white_hit=int((success&white).sum()),flowers=int((fl&success).sum()),ids=np.flatnonzero(success).tolist())
        j=841
        need(items[j]['noun']=='wild sage' and items[j^2]['noun']=='bulangan','example')
        for mode,v,t in zip(['native','tail32'],raw,[(u[j].astype('uint32')<<16).view('float32'),fp[j]]):
            examples[bg+'_'+mode]=dict(plant=items[j]['noun'],reference=labels[ref[pair[j]]],peer=items[j^2]['noun'],
                 result=[labels[b] for b in v[j].argmax(1)],purple_minus_blue=(v[j,:,7]-v[j,:,1]).tolist(),
                 uFree=float(t[off]),uPair=float(t[off+1]),uFour=float(t[off+3]))
    # Exploratory sensitivity to flower-reference imbalance. Never pool fruit into either group.
    sensitivity={}
    for title,g in [('allWhite',ref==9),('allNonwhite',ref!=9),('stableWhite',stable&(ref==9)),('stableNonwhite',stable&(ref!=9))]:
        sample=fl&g[pair];r={}
        for mode,fields in data07(probe.D):
            for key,z in fields.items():
                for j,fr in enumerate(FRAMES):
                    v=z[sample&(idx//680==j)].astype(float)
                    t=v[:,1]-v[:,0];d={}
                    for direction,p in [('copy',v[:,4]-v[:,0]),('restore',v[:,1]-v[:,5])]:
                        d[direction]=float(score0(t,p))
                    r[mode+'_'+key+'_'+fr]=d
        sensitivity[title]=dict(pairs=int(g.sum()),families=len(set(fam(q)[g])),n=int(sample.sum()),R=r)
    return dict(example=examples,top=byGroup,overlap=len(sets[0]&sets[1]),sensitivity=sensitivity,
                reference=dict(Counter(labels[c] for c in ref)),stableReference=dict(Counter(labels[c] for c in ref[stable])))
def main():
    bind();ix=read(OUT/'audit.json');need(ix['script']==file_sha(HERE/'p4508_local.py') and ix['prior']==REF07,'source')
    groups={k:checked(k) for k in ['probe','predict','identity','cube','direct','guard']}
    for k in ['probe','predict','identity']:need(groups[k]==ix['stages'][k]['index'],'core')
    for name,script in [('cube','cube'),('direct','contrast'),('guard','guard')]:
        p=read(OUT/name/'offline_plan.json')
        need(file_sha(HERE/f'p4508_{script}.py')==p.get('runner',p.get('code')),'script')
    _,q,_,_=protocol(probe);data=sanity(q)
    file=OUT/'summary.json'
    if not file.exists():save(file,data)
    need(read(file)==data,'summary')
    rep=dict(summary=file_sha(file),script=file_sha(Path(__file__)),audit=file_sha(OUT/'audit.json'),offline=True,
        stages=groups,failed=check_failure(),retired=file_sha(OUT/'contrast/cleanup.json'),runner=ix['script'],prior=REF07)
    final=OUT/'complete.json'
    if not final.exists():save(final,rep)
    need(rep==read(final),'consolidation')
    print(parent.now(),file_sha(final),data['top'],data['overlap'])
if __name__=='__main__':main()
