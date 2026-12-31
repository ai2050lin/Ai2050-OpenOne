"""Discovery only uses the fit partition. Never read intervention labels."""
from p4793_panel import *
from safetensors import safe_open
def weight(name,ids=None):
    w=MODELS['glm'];path=w/read(w/'model.safetensors.index.json')['weight_map'][name]
    with safe_open(path,framework='pt',device='cpu')as f:
        a=f.get_tensor(name)
        return (a if ids is None else a[ids]).float().numpy()
def main():
    check_write(R,8<<30)
    assert not(R/'lock.json').exists()
    verify(R/'seal.json')
    root=R/'base'
    for k,h in read(root/'done.json').items():assert sha(root/k)==h
    b=read(root/'outputs.json');m=read(R/'panel.json');tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    assert all(findstep(x,tk)==x['at']for x in b)
    f=[r for r in b if r['role']=='fit'and r['at']>0];print('usable',collections.Counter(x['role']for x in b if x['at']>0))
    z=np.load(root/'nodes.npz')
    bank={s:z[s+'z']for s in 'AD'}
    np.savez(R/'bank.npz',**bank)
    down=weight('model.layers.36.mlp.down_proj.weight')
    groups={};scores={}
    allfit=[x['seq']for x in f]
    scale=np.linalg.norm(down,axis=0)
    for pos,col in [('A','action'),('D','detail')]:
        ids=[x['tokens'][0 if pos=='A'else x['at']] for x in f]
        readout=weight('lm_head.weight',ids);y=bank[pos][allfit]
        rms=np.sqrt(np.mean(y**2,0))*scale
        for name in sorted(set(x[col]for x in f)):
            good=np.array([x[col]==name for x in f])
            other=~good if pos=='A' else np.array([x[col]!=name and x['action']==verbs[name]for x in f])
            names=sorted(set(x['name']for x in f if x[col]==name))
            if len(names)<2 or not other.any():continue
            proj=(readout[good].mean(0)-readout[other].mean(0))@down
            dz=y[good].mean(0)-y[other].mean(0)
            score=dz*proj
            ix=np.argsort(-score)[:32]
            assert score[ix].min()>0
            groups[name]=dict(site=pos,names=names,fit=np.array(allfit)[good].tolist(),units=ix.tolist(),score=score[ix].tolist())
            scores[name]=np.stack([dz,proj,rms,score])
    used={j for g in groups.values()for j in g['units']}
    for key,g in groups.items():
        usedhere=used.copy();ctrl=[]
        rms=scores[key][2]
        for n in g['units']:
            j=next(int(i) for i in np.argsort(abs(rms-rms[n]))if i not in usedhere)
            ctrl.append(j);usedhere.add(j)
        g['ctrl']=ctrl
    np.savez(R/'ranking.npz',**scores)
    cases={};donors=[x for x in b if x['role']=='donor'and x['at']>0]
    for r in b:
        if r['role']!='test'or r['at']<1 or r['detail']not in groups or r['action'] not in groups:continue
        def pref(y):
            return (y['tokens'][0]!=r['tokens'][0],y['form']!=r['form'],bool(set(y['name'].split())&set(r['name'].split())),abs(y['at']-r['at']),y['seq'])
        pool=sorted([x for x in donors if x['action']==r['action']],key=pref)
        s=next((x for x in pool if x['detail']==r['detail']),None)
        o=next((x for x in pool if x['detail']!=r['detail']),None)
        if not s or not o:continue
        match=all(not any(pref(v)[:2])for v in (s,o))
        cases[str(r['seq'])]=dict(at=r['at'],tokens=r['tokens'],s=s['seq'],o=o['seq'],match=match,primary=match and r['form']==0 and not r['legacy'])
    arms=dict(natural='nn',A='zn',D='nz',AD='zz',controlA='cn',controlD='nc',controlAD='cc',wrongA='xn',wrongD='nx',
        sameA='sn',otherA='on',sameD='ns',otherD='no',sameAD='ss',otherAD='oo')
    print('groups',len(groups),list(groups),'n',len(cases),'primary',sum(x['primary']for x in cases.values()),'matched',sum(x['match']for x in cases.values()),'branches',len(cases)*len(arms))
    assert cases
    write(R/'test.json',dict(cases=cases,receivers=list(map(int,cases)),arms=arms,groups=groups))
    write(R/'lock.json',links([src/'p4793_lock.py',R/'seal.json',root/'done.json',R/'test.json',R/'ranking.npz',R/'bank.npz']))
if __name__=='__main__':main()
