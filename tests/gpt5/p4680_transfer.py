"""Extra control frozen before any evaluation. Paired material sets, disjoint ingredient tokens."""
from p4680_run import *

def plan(tag,folder):
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    materials_test=materials(False)
    def ids(name):
        return set(tok.encode(' '+name,add_special_tokens=False).ids)
    doc=read(B/f'{tag}_test.json')
    mapping=[]
    for i,r in enumerate(doc['rows'][:doc['n']]):
        if r['kind']!='material' or r['a']==r['b']:
            mapping.append(None)
            continue
        current=r['group']
        partner=current^1
        tset=materials_test[current]
        pset=materials_test[partner]
        used=ids(tset[r['a']][0])|ids(tset[r['b']][0])
        target=r['outer'] if r['inner'] else r['inside']
        available=[j for j,(name,c) in enumerate(pset) if not (used&ids(name))]
        match=[j for j in available if colors.index(pset[j][1])==target]
        neutral=[j for j in available if colors.index(pset[j][1]) not in (r['outer'],r['inside'])]
        if not match or len(neutral)<2:
            mapping.append(None)
            continue
        def donor(source,goal):
            a,b=(source,goal) if r['inner'] else (goal,source)
            return partner*64+16*a+4*b+i%4
        j,k=neutral[:2]
        mapping.append([donor(j,match[0]),donor(j,k),donor(k,match[0]),donor(k,j)])
    return mapping

class Transfer(Cross):
    def prepare(self,h):
        super().prepare(h)
        table=read(B/'extra.json')[s.tag]
        mapping=gpu([v if v else [i]*4 for i,v in enumerate(table)])
        self.site['extra']=array(mapping)
        self.site['valid']=np.array([v is not None for v in table])
        residual=self.arms['R']-h
        for name,donor in zip(['equal1','other1','equal2','other2'],mapping.T):
            change=F.normalize(residual[donor])*residual.norm(dim=1,keepdim=True)
            self.arms[name]=self.arms['A']+change

@t.no_grad()
def execute():
    Transfer().execute()

if __name__=='__main__':
    old.verify(B/'seal.json')
    if len(sys.argv)==1:
        assert not (B/'extra_lock.json').exists()
        assert not any((B/k).exists() for k in 'qg')
        mapping={tag:plan(tag,f) for tag,f in zip(models,[Q,G])}
        print({k:sum(r is not None for r in rows) for k,rows in mapping.items()})
        write(B/'extra.json',mapping)
        files=[Path(__file__),B/'extra.json',B/'extra.md',B/'seal.json',code/'p4680_metrics.py']
        write(B/'extra_lock.json',{str(f.relative_to(ROOT)):sha(f) for f in files})
    else:
        old.verify(B/'extra_lock.json')
        runner.B=B
        runner.start(execute)
