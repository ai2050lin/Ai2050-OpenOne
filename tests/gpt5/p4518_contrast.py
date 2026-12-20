"""Post hoc: no baseline-word subtraction and same target population across naming systems."""
from p4518_base import *
C18=BASE18/'contrast'
def contrast18(q,log):
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    t=np.load(TR17/'local'/'projection.npz');s=np.load(S18/'local'/'panel.npz')
    selected=s['proj'][:,0,:,:2].sum(1);up=t['measured'][:,1,:2].astype(float)
    final=zero16(z[:,:11].astype(float))
    early=zero16(lens[34,:,3].astype(float));base=f[:,:,[1,4]]
    ii=[];names=[];same=[];tail=[]
    for (fam,gen),group in bygen17(m,te):
        for i,j in itertools.combinations(group,2):
            a,c=m['a'][i],m['a'][j]
            if not (' ' in a['common'] and ' 'in c['common']):continue
            ii.append([i,j]);names.append((fam,gen));same.append(a['gold']==c['gold'])
            tail.append(a['common'].split()[-1]==c['common'].split()[-1])
    i,j=np.array(ii).T
    raw=dict(focus=selected[h],lens=early[base],actual=final[base],observed=up[h])
    ref=dict(focus=selected[k],lens=early[b],actual=final[b],observed=up[k])
    delta=lambda v:v[i]-v[j]
    out=[];summ=[];same=np.array(same);tail=np.array(tail)
    for no,(kind,pick) in enumerate([('all',np.ones(len(i),bool)),('same',same),('different',~same),('sameTail',tail),('otherTail',~tail)]):
        group=defaultdict(list)
        for x in np.flatnonzero(pick):group[names[x]].append(x)
        g=[(key,np.array(a))for key,a in group.items()]
        nf=len(set(a[0]for a in group))
        for source,target in [(0,0),(1,1),(0,1),(1,0)]:
            for adjust in [False,True]:
                a={tag:delta(v-ref[tag] if adjust else v)for tag,v in raw.items()}
                if kind=='sameTail' and adjust:need(max(abs(delta(v)[pick]).max()for v in ref.values())==0,'shared reference')
                for task in ['up','color']:
                    X=dict(panel=a['focus'],measured=a['observed'])if task=='up'else dict(panel=a['focus']@t['gamma'][:2],lens=a['lens'],measured=a['actual'])
                    y=X['measured'][:,target,::-1]
                    for tag,v in X.items():
                        R=predict17(v[:,source],y,g)[0]
                        v0=ci17(R)
                        row=dict(group=kind,pairs=int(pick.sum()),genera=len(g),families=nf,source=['taxon','common'][source],
                             target=['taxon','common'][target],baseline='subtracted'if adjust else 'none',task=task,method=tag,
                             R=v0[0],lo=v0[1],hi=v0[2])
                        out.append(row)
                        if kind=='all' and source==0 and target==1:summ.append(row)
        log(kind,no+1,5)
    return dict(transfer=summ),out,summ
if __name__=='__main__':
    stage18(C18,contrast18,dict(common=SPEC18,posthoc='After weak cross-name scores. All within-genus pairs of evaluation species with both multiword common names. Test full A-B vs (A-GA)-(B-GB) at identical population and signed orientation. Compare four within/cross naming directions, always opposite prompt, pooled. measured uses actual source output, a reliability diagnostic, not an early prediction. No new tuning or pass claim.'),[S18,F18])
