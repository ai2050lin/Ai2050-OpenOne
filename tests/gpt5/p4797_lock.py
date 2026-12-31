from p4797_panel import *
def select(p):
    take=[a['seq']for a in p['rows']if a['fit']and not a['alias']and a['slot']=='skin']
    assert len(take)==64
    teams={}
    for j in range(14,26):
        f=np.load(R/f'base/mlp{j}.npz')
        z=f['z'][take].reshape(16,4,-1)
        score=z.std(0).mean(0)*f['scale']
        order=np.argsort(-score)
        teams[j]=dict(units=order[:16].tolist(),ctrl=order[16:32].tolist(),top=score[order[:32]].tolist())
    return teams
def spans(p,x):
    return [p['seq'][x['seq']][i]for i in p['spans'][x['seq']]]
def choices(b,p):
    data=[]
    for i,x in enumerate(b[::2]):
        y=b[2*i+1]
        assert x['entity']==y['entity'] and y['slot']=='flesh'
        if min(x['at'],y['at'])<0:continue
        a=x['colors'][0];c=y['colors'][0]
        if a!=x['label']or c!=y['label']or x['fit']:continue
        last=p['spans'][2*i][-1]
        if p['seq'][2*i][:last+1]!=p['seq'][2*i+1][:last+1]:continue
        data.append(dict(root=x['entity'],alias=x['alias'],word=x['name'],skin=a,flesh=c,slot=2*i,
            form=x['form'],parts=spans(p,x),food=x['food'],echo=x['echo'],added=x['added']))
    g=collections.defaultdict(list)
    for x in data:g[x['root'],x['alias']].append(x)
    sels=[];allq=[]
    for (root,t),vs in sorted(g.items()):
        if vs[0]['skin']==vs[0]['flesh']:continue
        cand=[]
        for (root2,t2),ys in g.items():
            if root2!=root or t==t2:continue
            for (root3,t3),zs in g.items():
                if root3==root or zs[0]['skin']!=vs[0]['skin'] or zs[0]['flesh']==vs[0]['flesh']:continue
                if t3!=t2:continue
                for x in vs:
                    for y in ys:
                        z=min(zs,key=lambda r:(r['form']!=y['form'],abs(len(r['parts'])-len(y['parts'])),r['form']))
                        free=not any(a['echo']or a['food'] for a in (x,y,z))and not(set(x['parts'])&(set(y['parts'])|set(z['parts'])))
                        forms=sorted(set(u['form']for u in vs)&set(u['form']for u in ys)&set(u['form']for u in zs))
                        strict=free and len(forms)>=2 and t+t2==1 and x['form']==y['form']==z['form']==forms[0]
                        cand.append(dict(root=root,t=t,alias=y['word'],wrong=z['word'],source=y['slot'],foil=z['slot'],free=free,strict=strict,forms=forms,match=x['form']==y['form']==z['form'],same=y['form']==z['form'],length=abs(len(y['parts'])-len(z['parts'])),start=x['form']))
        allq.extend(cand)
        # Same-language foil for alias. A separate K control also operates where aliases are unavailable.
        c=min(cand,key=lambda a:(not a['strict'],not a['free'],not a['match'],not a['same'],-len(a['forms']),a['length'],a['start'],a['wrong'])) if cand else None
        rank=(c['forms']if c and c['strict']else [c['start']]if c else [])
        for x in sorted(vs,key=lambda x:(x['form']not in rank,x['form']))[:2]:
            options=[r for r in data if r['root']!=root]
            other=min(options,key=lambda r:(r['form']!=x['form'],len(r['parts'])!=len(x['parts']),r['skin']!=x['skin'],r['flesh']==x['flesh'],r['alias']!=t,r['root']))
            sels.append(dict(**x,k=other['slot'],pair=c))
    return sels,allq,data
def build():
    b=verified('base');p=read(R/'panel.json');sel,candidates,good=choices(b,p)
    teams=select(p)
    print('valid, selected, roots, alias, strict',len(good),len(sel),len(set(x['root']for x in sel)),sum(bool(x['pair'])for x in sel),sum(bool(x['pair']and x['pair']['strict'])for x in sel),flush=True)
    cases=[];rows=[];refs=[];queries=[]
    def idx(i,op='base',donor=-1):
        r=[i,op,donor]
        if r not in refs:refs.append(r)
        return refs.index(r)
    for pair,x in enumerate(sel):
        c=x['pair']
        for part in (0,1):
            i=x['slot']+part;a=b[i]
            case=len(cases)
            arms='natural q k l qk ql kl qkl realQ realOther opposite off ctrl restoreV erase only onlyCtrl'.split()
            if c:arms+='alias wrong vAlias vWrong'.split()
            cases.append(dict(seq=i,pair=pair,arms=arms,expected=a['tokens'][a['at']:]))
            for arm in arms:
                donor=-1
                if arm in ['alias','vAlias']:donor=c['source']
                if arm in ['wrong','vWrong']:donor=c['foil']
                op='off'if arm=='restoreV'else arm if arm in ['off','ctrl','alias','wrong']else 'base'
                rows.append(dict(seq=i,case=case,arm=arm,base=idx(i,op,donor if op in ['alias','wrong']else -1),selfId=idx(i),
                                 opposite=idx(i^1),foreign=idx(x['k']),donor=idx(donor if donor>=0 else i)))
    doc=dict(model=p['model'],seq=[p['seq'][i]+a['tokens'][:max(0,a['at'])]for i,a in enumerate(b)],spans=p['spans'],teams=teams,
             refs=refs,rows=rows,cases=cases,pairs=sel,heads=[15,6,9,12],ctrl=[7,4,2,23])
    print('cases, branches, cached',len(cases),len(rows),len(refs))
    if 'lock'in sys.argv:
        assert not(R/'lock.json').exists() and 0<len(rows)<7500
        write(R/'test.json',doc);write(R/'eligibility.json',dict(good=good,choices=candidates))
        write(R/'lock.json',links([R/n for n in ('seal.json','test.json','base/done.json','eligibility.json','cross.md')]+[src/('p4797_'+n+'.py')for n in ('lock','route')]))
if __name__=='__main__':build()
