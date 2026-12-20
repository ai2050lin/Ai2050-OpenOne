"""P4514. Frozen-window transfer to older, disjoint-species flower contrasts."""
from p4514_controls import *
WITHIN=BASE14/'within'
OLD={'p4477':['natural','ecab1d4241adef434ff15e76f86e82ca975b483cc73f2186eff257ddc2f18ef4'],
     'p4478':['fresh','b4ca67c639329c070a4457d5635345156bc32bdee3e48d7e0c3f62e2374e6f2e']}
WITHSPEC=dict(sources=OLD,choice='After P4514 controls on same-color genera. Transfer part window hs33..40 unchanged to 85 DIFFERENT-color same-genus pairs from P4477/78 (old exposed, no species reused, 40 families absent from selection). Old NP/PN answers, scientific and common. No training. Known candidate colors for evaluation only.',
    test='Using native final norm and color rows, paired margin = score(A,a)-score(A,b)+score(B,b)-score(B,a), evaluated per register, prompt, order, layer, site. Primary = mean success with half ties across 8 layers then equally across 4 NP panels. Draw 4000 family bootstrap replicates seed4475. Show genus counts, cluster and joint all-positive by average margin. Also compare part with own fruit score in P4478 only. Reference is flower only.',
    decision='Require NP part mean>=.65 with family lower>.5 both on all and on families absent from P4514 discovery, >=.60 each panel, paired advantage >=.05 with lower>0 over both NP name-only and same site hs20..27. Require PN part exactly identical before name. Test against fruit in P4478 NP, advantage >=.05 lower>0. Distinguish final-layer hard answering both species using full vocabulary. PN name, common boundary and endpoint descriptive. No address or causality claim.',
    budget='CPU offline, <=96 MiB output, 2 minutes, verify all inputs; no prompt modification or new model run.')
def old14(q):
    meta={};arrays={};species=None;idx={}
    for src0,(name,ref) in OLD.items():
        base=BASE14.parent/src0;d=base/name/'local';audit=read(base/'verification.json')
        need(file_sha(base/'verification.json')==ref and file_sha(d/'index.json')==audit['stages'][name]['index'],'history')
        need(src.inventory(d)==read(d/'index.json')['files'],'raw history')
        k=read(d/'questions.json')
        need(k['snapshot']==q['snapshot'] and all(k['design'][key]==q['design'][key] for key in ['colors','choices']),'model')
        x=[v for v in k['cases'] if v['stage']=='main']
        need(len(x)==len(np.load(d/'main_base.npz')['scores']),'rows')
        if species is None:species=[r['taxon'] for r in x if r['field']=='flower' and r['panel']=='diff' and r['order']=='NP' and r['name']=='taxon']
        need(len(set(species))==len(species)==170 and not (set(species)&{v['taxon'] for v in grid14(q)['terms']}),'disjoint')
        arrays[src0]=d
        for part in (['flower'] if src0=='p4477' else ['flower','fruit']):
            tag=src0+'_'+part
            lookup={(r['taxon'],r['name'],r['order']):i for i,r in enumerate(x) if r['panel']=='diff' and r['field']==part}
            ids=[lookup[(sp,n,o)] for sp in species for n in ['taxon','common'] for o in ['NP','PN']]
            need(len(set(ids))==len(lookup)==680,'canonical')
            idx[tag]=np.array(ids)
            meta[tag]=[x[i] for i in ids]
            for v in meta[tag]:
                need(v['pos']==[max(v['spans']['N']),max(v['spans']['P']),max(v['pos'][:2])+1,len(v['ids'])-1],'sites')
    for a,b0,c in zip(*meta.values()):
        need(all(a[k]==b0[k]==c[k] for k in ['taxon','noun','name','family','order','genus','code']) and a['gold']==b0['gold'],'join')
    m=meta['p4477_flower']
    for i in range(0,680,8):
        need(len({v['genus'] for v in m[i:i+8]})==len({v['family'] for v in m[i:i+8]})==1 and
             len({v['gold'] for v in m[i:i+4]})==len({v['gold'] for v in m[i+4:i+8]})==1 and m[i]['gold']!=m[i+4]['gold'],'pair')
    return arrays,idx,m
def within(q,log):
    parent14=index14(CTRL);paths,idx,m=old14(q);lens,_=native_weights(q)
    f=np.array([r['family'] for r in m[::8]]);new=~np.isin(f,fam(q))
    need(len(set(f))==59 and len(set(f[new]))==40,'family')
    targets=np.array([r['gold'] for r in m[::4]]).reshape(85,2)
    raw=np.stack([np.load(root/'main_base.npz')['scores'][idx[s+'_flower']] for s,root in paths.items()])
    answers=grid.b.color(raw.reshape(-1,16),q).reshape(2,85,2,2,2)
    correct=answers==targets[None,:,:,None,None]
    def margin(scores):
        def take(j,c):return scores[np.arange(85),j,:,:,:,targets[:,c]]
        return take(0,0)-take(0,1)+take(1,1)-take(1,0)
    frames=list(idx);diff={};depths=[*range(20,28),*range(33,41)]
    errs=[];agreements=[]
    for j,l in enumerate(depths):
        quota(WITHIN);data=[]
        for k,tag in enumerate(frames):
            t=paths[tag.split('_')[0]];x=f64(np.load(t/f'main_hs{l:02d}.npy',mmap_mode='r')[idx[tag]]).astype('f')
            x=x.reshape(85,2,2,2,4,-1)
            need(np.array_equal(x[:,0,:,1,1],x[:,1,:,1,1]),'PN hidden future')
            if k==1:before=x[:,:,:,0,0]
            if k==2:need(np.array_equal(before,x[:,:,:,0,0]),'NP hidden future')
            z=lens(x).astype(float)
            if l==40 and k<2:
                t0=z[...,3,:].reshape(680,11);gt=raw[k,:,:11]
                errs.append(float(abs(t0-gt).max()));agreements.append(float((best14(t0)==best14(gt)).mean()))
            data.append(margin(z))
        diff[l]=np.stack(data)
        if j%3==0:log('hs'+str(l),j+1,16)
    need(max(errs)<=.15 and min(agreements)>=.995,'anchors '+str((errs,agreements)))
    z=np.stack(list(diff.values())) # depth, source, genus, register, order, site
    need(np.max(abs(z[:,:,:,:,1,1]))==0,'future')
    def success(x):return .5+.5*signs(x)
    def score(x):return success(x).mean((0,1,3))
    x=z[8:,:2,:,: ,0,1];part=score(x)
    report={};rows=[];cases=[]
    for scope,select in [('all',np.ones(85,bool)),('outside',new),('shared',~new)]:
        ff=f[select];w=draw14(ff);w/=w.sum(1,keepdims=True)
        def ci14(val):
            v=w@val[select]
            return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
        a=ci14(part);pan=success(x[:,:,select]).mean((0,2))
        gain={k:ci14(v) for k,v in dict(name=part-score(z[8:,:2,:,:,0,0]),early=part-score(z[:8,:2,:,:,0,1]),
            fruit=score(x[:,1:])-score(z[8:,2:,:,:,0,1])).items()}
        ok=bool(a[0]>=.65 and a[1]>.5 and pan.min()>=.6 and all(v[0]>=.05 and v[1]>0 for v in gain.values()))
        by={}
        for j,order in enumerate(['NP','PN']):
            for h,site in enumerate(['name','part','both','end']):
                v=z[8:,:2,:,:,j,h];a1=ci14(score(v))
                by[order+'_'+site]=a1
                rows.append(dict(scope=scope,order=order,site=site,mean=a1[0],lower=a1[1],upper=a1[2],
                    joint=int((v.mean(0)[:,select]>0).all((0,2)).sum()),n=int(select.sum())))
        report[scope]=dict(n=int(select.sum()),families=len(set(ff)),part=a,panels=pan.tolist(),gain=gain,passed=ok,by=by,
            allPNNP=int(correct[:,select].all((0,2,3,4)).sum()),allNP=int(correct[:,select,:,: ,0].all((0,2,3)).sum()),
            full=correct[:,select].mean((1,2)).tolist(),joint=int((x.mean(0)[:,select]>0).all((0,2)).sum()),
            jointWrong=int((x.mean(0)[:,select]<0).all((0,2)).sum()),fruit=ci14(score(z[8:,2:,:,:,0,1])),
            delta=ci14(score(x[:,1:]-z[8:,2:,:,:,0,1])))
    for i in range(85):
        for j,l in enumerate(depths):
            cases.append(dict(case=str(i)+'_'+str(l),family=f[i],genus=m[8*i]['genus'],outside=bool(new[i]),
                taxa='|'.join(r['taxon'] for r in m[i*8:i*8+8:4]),names='|'.join(r['noun'] for r in m[i*8+2:i*8+8:4]),
                ref=' '.join(map(str,targets[i])),full=' '.join(map(str,answers[:,i].ravel())),margins=' '.join(map(str,z[j,:,i].ravel()))))
    return dict(controls=parent14,anchor=[errs,agreements],scopes=report,passed=report['all']['passed'] and report['outside']['passed'],
        case_order='source(4477 flower,4478 flower,4478 fruit), register(taxon,common),order(NP,PN),position(name,part,both,end); full only two flower frames then species, register, order'),cases,rows
if __name__=='__main__':stage14(WITHIN,within,WITHSPEC)
