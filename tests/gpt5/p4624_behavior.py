from p4624_base import *
from p4623_behavior import totals,ci23
def main():
    check_write(Z,1<<24)
    cal=sys.argv[1]=='cal'
    dst=Z/('selection.json'if cal else 'outcome.json')
    assert not dst.exists()
    src=done('cal1' if cal else 'edit1')
    f=np.load(src/'result.npz')
    ids=f['ids'];n=len(ids);v=[panel()[i]for i in ids]
    b=f['y'][:,0].astype(float);y=f['y'][:,1:].reshape(n,-1,2,20,13).astype(float)
    uniform=b.copy();uniform[:,:12,1]+=6;uniform[:,16:,1]+=6
    report={};u={};admissible=[]
    for j,a in enumerate([*f['alpha'],'uniform']):
        name=str(a)
        scores=y[:,j] if name!='uniform' else np.stack([uniform,uniform],1)
        tab,m=totals(scores,b,v)
        tab['eligibleGoals']=int(m['goal'][m['eligible']].sum())
        tab['external']=int(m['harm'][:,:,16:].sum())
        margin=scores[:,:,:8,1]-np.delete(scores[:,:,:8,:11],1,-1).max(-1)
        small=np.stack([margin[:,r,r::2].min(1)for r in range(2)],1)
        tab['minMargin']=ci23(small)
        if name!='uniform':tab['norm']=float(f['norms'][:,j,:,1].mean())
        if j==0:plain=m
        elif name!='uniform':
            tab['dg']=ci23(m['goal']*1.-plain['goal'])
            tab['dh']=ci23((m['harm']*1.-plain['harm']).sum(-1)/16)
            tab['ratio']=tab['norm']/report['0.0']['norm']
            tab['matched']=abs(tab['dg'][0])<=.05 and abs(tab['ratio']-1)<=.02
            if tab['matched']:admissible.append(float(a))
        report[name]=tab
        u.update({name+'_'+k:v0 for k,v0 in m.items()})
        print(name,tab['goals'],tab['harm'],tab['full'],tab['both'],tab.get('ratio'),tab.get('matched'))
    report['source']=sha(src/'done.json')
    if cal:
        report['chosen']=max(admissible,default=.08)
        report['qualified']=bool(admissible)
    else:
        assert read(src/'check.json')['selection']==sha(Z/'selection.json')
        report['selection']=sha(Z/'selection.json')
    np.savez(dst.with_suffix('.npz'),**u)
    write(dst,report)
if __name__=='__main__':main()
