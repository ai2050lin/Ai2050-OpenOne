"""Post-hoc paired step-size diagnostics. .4 prediction uses the already evaluated larger trial."""
from p4606_train import *
def paired(tag):
    ld=ok6(tag);hist=jsonread(ld/'progress.json');points=np.load(ld/'points.npz')
    ix,z,bd=design6()
    results=[];seen=set()
    for key,h in hist.items():
        j=int(key[-1]);T,P0,sub=split6(j)
        for i,v in enumerate(h['visits']):
            if len(v['trials'])!=2:continue
            def get(s):return points[f'{i}_{key}_{s}']
            x=get('s');y=get('trial0');u=get('trial1')
            a=get('alpha')*v['trials'][0]['length']
            sig=(j,hashlib.sha256(x[sub].tobytes()+a.tobytes()).hexdigest())
            if sig in seen:continue
            seen.add(sig)
            l=get('H')@a
            full=margins6(y,z)-margins6(x,z);small=margins6(u,z)-margins6(x,z)
            def changes(s):
                change=s[P0].argmax(-1)!=x[P0].argmax(-1)
                dest=s[P0].argmax(-1)
                return [int(change.sum()),int((change&np.isin(dest,[1,7])).sum())]
            for group,idx in [('primary',P0),('other',P0+N),('teacher',np.array(v['active']))]:
                rms=lambda q:float(np.sqrt(np.mean(q[idx]**2)))
                results.append(dict(key=key,visit=i,group=group,n=len(idx),step=v['trials'][0]['length'],
                        linear=rms(l),actual=rms(full),actualSmall=rms(small),
                        fullError=rms(full-l),shortError=rms(small-.4*l),secantError=rms(small-.4*full),
                        quadraticError=rms(small-(.4*l+.16*(full-l))),flipLarge=changes(y),flipSmall=changes(u)))
    summary={}
    for g in ('primary','other','teacher'):
        for k in ('adapt1','dual'):
            v=[r for r in results if r['group']==g and (r['key'].startswith('adapt1')==(k=='adapt1'))]
            rms=lambda name:float(np.sqrt(np.average([r[name]**2 for r in v],weights=[r['n'] for r in v])))
            s={name:rms(name)for name in ['linear','actual','actualSmall','fullError','shortError','secantError','quadraticError']}
            s.update(n=len(v),better=sum(int(r['quadraticError']<r['shortError'])for r in v),
                     flipLarge=np.sum([r['flipLarge'] for r in v],0).tolist(),flipSmall=np.sum([r['flipSmall']for r in v],0).tolist())
            summary[g+'_'+k]=s
            print(g,k,len(v),np.round(list(s.values())[:7],5),s['better'],s['flipLarge'],s['flipSmall'])
    save(V6/'paired.json',dict(rows=results,summary=summary))
if __name__=='__main__':paired(sys.argv[1])
