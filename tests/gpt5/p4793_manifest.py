"""Hash and re-read the native atlas, locked inputs, outputs and replay controls."""
from p4793_panel import *
import json,csv
def main():
    chk='verify'in sys.argv
    verify(R/'verified.json','weights'in sys.argv);verify(R/'seal.json');verify(R/'lock.json')
    panel=read(R/'panel.json');spec=read(R/'test.json');base=read(R/'base/outputs.json');t=read(R/'test/outputs.json')
    assert panel['model']==describe('glm')
    names={r:{x['name']for x in base if x['role']==r}for r in ['fit','donor','test']}
    assert sum(map(len,names.values()))==len(set.union(*names.values()))==359
    for i,d in spec['cases'].items():
        r=base[int(i)];assert r['role']=='test'and r['at']==d['at']>0
        for k in ['s','o']:
            u=base[d[k]];assert u['role']=='donor'and u['action']==r['action']and u['at']>0
            assert (u['detail']==r['detail'])==(k=='s')
    for key,g in spec['groups'].items():
        assert len(set(g['units']+g['ctrl']))==64 and set(g['names'])<=names['fit']
    audits={}
    for part in ['base','test']:
        p=R/part
        for k,h in read(p/'done.json').items():assert sha(p/k)==h
        assert read(p/'plan.json')['seal']==sha(R/'seal.json')
        checks=read(p/'audit.json')['checks'];assert checks and max(checks)<.1
        audits[part]=dict(run=sha(p/'done.json'),zero=float(np.load(p/'trace.npz')['zero']),checks=checks)
    a=read(R/'analysis.json');assert a['cases']==len(t)==len(spec['receivers'])*len(spec['arms'])
    with (R/'case_results.jsonl').open(encoding='utf8')as f:q=[json.loads(x)for x in f]
    assert [x['trace']for x in q]==t
    z={r['seq']:r for r in q if r['arm']=='natural'}
    assert sorted(i for i,r in z.items()if not r['exact'])==sorted(a['replayFailed'])
    for row in a['counts']:
        if row['scope']not in ('all','primary'):continue
        x=[r for r in q if r['arm']==row['arm']and r['seq']not in a['replayFailed'] and (row['scope']=='all'or r['primary'])]
        assert len(x)==row['n']and sum(r['Aflip']for r in x)==row['Aflip']and sum(r['Dflip']for r in x)==row['Dflip']
        assert sum(r['category']=='other'for r in x)==row['other']
    for row in a['rescue']:
        if row['scope']!='all':continue
        k=row['arm'];sel={r['seq'] for r in q if r['arm']==k and not r['exact']and r['stop']!='limit'and r['seq']not in a['replayFailed']}
        assert len(sel)==row['n']
        for t1 in ['same','other']:
            assert row[t1]==sum(r['seq']in sel and r['arm']==t1+k and r['exact'] for r in q)
    for name,size in [('units',64*len(spec['groups'])),('natural',len(base)),('nodes',len(spec['receivers'])*64)]:
        with (atlas/(name+'.csv')).open(encoding='utf-8-sig')as f:assert len(list(csv.DictReader(f)))==size
    for file in (R/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):assert(file.parent/path).is_file(),path
    obj=dict(phase=4793,local=True,model=panel['model'],n=len(t)+len(base),power=panel['power'],audit=audits,result=a,verdict=(R/'verdict.md').read_text('utf8').strip())
    if chk:assert read(R/'conclusion.json')==obj
    else:assert not(R/'final.json').exists();write(R/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4793*.py'),*atlas.rglob('*'),*R.rglob('*')]if p.is_file()and p!=R/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(R/'final.json')['sha256']
    else:write(R/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local reproduction. Inputs and discovery, native gate/up and sufficient generation histories, audit and analysis. No central upload.'))
    print('OK',len(h),round(size/2**20,2),'MiB',obj['n'],'maxZero',audits['test']['zero'])
if __name__=='__main__':main()
