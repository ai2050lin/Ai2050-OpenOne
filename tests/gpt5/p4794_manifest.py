"""Independent in-place checks of event alignment, replay, native unit identity, scoring and locked hashes."""
from p4794_stats import *
import time,sys
def main():
    chk='verify'in sys.argv
    verify(R/'verified.json','weights'in sys.argv)
    for f in ['seal','retry','firstlock','latelock','longlock','revisitlock']:verify(R/(f+'.json'))
    panel=read(R/'panel.json')
    assert panel['model']==describe('glm')
    b=verified('base')
    names={r:{x['name']for x in b if x['role']==r}for r in ['fit','donor','test']}
    assert sum(map(len,names.values()))==len(set.union(*names.values()))==219
    for x in b:
        assert x['text']==tk.decode(x['tokens'])and panel['seq'][x['seq']]==tk.encode(x['prompt']).ids
        assert findstep(x.copy(),tk)==x['at']
    groups=read(R/'groups.json')
    for l,G in groups.items():
        for key,u in G.items():
            if key.startswith('old_'):continue
            assert len(set(u['units']+u['ctrl']))==64 and all(b[j]['role']=='fit' for j in u['fit'])
            s=np.load(R/'rank.npz')[l+key]
            assert np.allclose(s[0]*s[1],s[2])and list(np.argsort(-s[2])[:32])==u['units']
    with (R/'case_results.jsonl').open(encoding='utf8')as f:q=[json.loads(x)for x in f]
    audits={};st={}
    for part in ('base','first','late','long','revisit'):
        p=R/part;out=verified(part)
        assert read(p/'plan.json')['seal']==sha(R/'seal.json')
        checks=read(p/'audit.json')['checks'];assert checks and max(checks)<.1
        a=np.load(p/'trace.npz')
        audits[part]=dict(run=sha(p/'done.json'),n=len(out),zero=float(a['zero']),checks=checks)
        assert float(a['zero'])<.01
        xx=[r for r in q if r['stage']==part];assert [x['trace']for x in xx]==out
        if part=='base':continue
        assert max(checks[:2])<.03
        spec=read(R/(part+'.json'));st[part]=read(R/(part+'Stats.json'))
        assert len(out)==st[part]['branches']==sum(len(h['arms']) for h in spec['rows'])
        by={(x['row'],x['arm']):x for x in xx};assert len(by)==len(xx)
        for i,h in enumerate(spec['rows']):
            assert spec['seq'][i]==tk.encode(h['prompt']).ids+h['history']
            for k,j in h['sources'].items():
                d=b[j];assert d['role']=='donor'and d['name']!=h['name']and (d['detail']==h['detail'])==(k!='o')
                if k!='o':assert (token(d)==h['target'])==(k!='v')
            for k in h['arms']:
                x=by[i,k];y=x['trace']
                assert x['answer']==tk.decode(h['history']+y['tokens'])
                assert (h['target']!=y['tokens'][0])==x['flip']
                assert abs(x['margin']-(x['score']-(y['logit'][0] if x['flip']else y['rival'][0][1])))<.01
                for j in y['applied']:
                    if j['op']!='n':assert abs(j['own']/(j['change']if j['op']in 'zcx'else j['retained'])-1)<.00011
        if part=='first':
            for row in st[part]['counts']:
                if row['scope']not in ('all','primary'):continue
                x=[by[i,row['arm']]for i,h in enumerate(spec['rows'])if by.get((i,row['arm']))and by[i,'natural']['exact'] and (row['scope']=='all'or (not h['echo']and not h['form']))]
                assert len(x)==row['n']and sum(z['hold']for z in x)==row['held']and sum(z['flip']for z in x)==row['flip']
        if part=='late':
            for tier,r in st[part]['result'].items():
                idx=[i for i,h in enumerate(spec['rows'])if h['tier']==tier and i not in st[part]['fail']]
                for k in ('hitboth','cleanboth','hitkeep','natural'):
                    assert sum(not by[i,k]['hold'] for i in idx)==r[k]['lost']
                assert np.isclose(np.mean([by[i,'hitkeep']['margin']-by[i,'hitboth']['margin']-by[i,'natural']['margin']+by[i,'cleanboth']['margin']for i in idx]),r['excessboth'][0])
    for name,size in [('units',64*24),('natural',len(b)),('first_nodes',64*st['first']['cases']),('late_nodes',64*st['late']['cases'])]:
        with (atlas/(name+'.csv')).open(encoding='utf-8-sig')as f:assert len(list(csv.DictReader(f)))==size
    for file in (R/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            if not chk and (file.parent/path).resolve()==(R/'final.json').resolve():continue
            assert (file.parent/path).is_file(),path
    obj=dict(phase=4794,local=True,model=panel['model'],n=len(q),power=panel['power'],audit=audits,result=st,verdict=(R/'verdict.md').read_text('utf8').strip())
    if chk:assert read(R/'conclusion.json')==obj
    else:assert not(R/'final.json').exists();write(R/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4794*.py'),*atlas.rglob('*'),*R.rglob('*')]if p.is_file()and p!=R/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(R/'final.json')['sha256']
    else:write(R/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local reproduction. Input panels, frozen native unit discovery, continuations, conditional replay and checks. No central upload.'))
    print('OK',len(h),round(size/2**20,2),'MiB',obj['n'],audits['long'])
if __name__=='__main__':main()
