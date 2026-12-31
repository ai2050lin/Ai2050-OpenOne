from p4796_readout import *
def build():
    verify(R/'lock.json');verified('route');check_write(folder,8<<30)
    assert not (folder/'fixedLock.json').exists()
    orig=read(R/'test.json')
    b=verified('base')+read(folder/'base/outputs.json')
    p=read(folder/'panel.json')
    seq=orig['seq']+[p['seq'][x['seq']]+x['tokens'][:max(x['at'],0)]for x in b[1464:]]
    spans=orig['spans']+p['spans'];refs=set();cases=[];rows=[]
    for n,q in enumerate(orig['pairs']):
        if q['reverse']or q['common']or q['alias']!=1:continue
        first=q['forms'][0];srcs={k:first[key][0]for k,key in zip(('source','alias','wrong'),'xyz')}
        for ix,x in enumerate(b):
            r=int(x['slot']=='flesh')
            if x['alias']or x['entity']!=q['root']or x['at']<0 or x['colors']!=[q['colors'][r]]:continue
            arms='natural erase only onlyCtrl fixed alias wrong altControl wrongControl noMLP noAttention normMLP normAttention noLate fineLate'.split()
            c=dict(pair=n,visit=0 if ix in first['x']else 1,common=r==0,seq=ix,label=x['colors'][0],expected=x['tokens'][x['at']:],src=dict(self=ix,**srcs),arms=arms,full=True,strict=first['strict'])
            refs.update(c['src'].values())
            rows.extend(dict(case=len(cases),seq=ix,arm=k)for k in arms);cases.append(c)
    d=dict(orig,seq=seq,spans=spans,cases=cases,rows=rows,refs=sorted(refs))
    write(folder/'fixed.json',d)
    write(folder/'fixedLock.json',links([folder/'fixed.json',folder/'fixed.md',folder/'base/done.json',R/'route/done.json',R/'lock.json',src/'p4796_fixed.py',src/'p4796_follow.py']))
    print('cases',len(cases),'arms',len(rows),'references',len(refs),flush=True)
if __name__=='__main__':build()
