"""Local integrity review only. No registry operations."""
from p4792_stats import *
def main():
    for k,h in read(R/'verified.json').items():
        if 'weights'in sys.argv or not k.startswith('models'):assert sha(ROOT/k)==h,k
    for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h,k
    assert len(rows)==223==len({(x['name'],x['task'])for x in rows})
    val={};results=[];runs={};material=read(old/'final.json')['sha256']
    assert sha(old/'prompts.json')==material[str((old/'prompts.json').relative_to(ROOT))]
    for tag in MODELS:
        p=R/tag;spec=read(R/(tag+'.json'))
        assert spec['model']==describe(tag) and len(spec['groups'])==18
        assert read(p/'plan.json')['seal']==sha(R/'seal.json')
        for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
        x=read(p/'check.json');assert x['run']==sha(p/'done.json') and x['n']==len(lines(p))==len(read(p/'outputs.json'))==2820
        for key,n in [('units',1152),('natural',14272)]:
            with (atlas/(tag+'_'+key+'.csv')).open(encoding='utf-8-sig')as f:assert len(list(csv.DictReader(f)))==n
        b=blocks(p);assert len(b)==446
        for s,g in b.items():
            assert set(g)==set(arms if rows[s//2]['cross']>=0 else arms[:-1])
        m=read(p/'summary.json')
        for v in m:
            q=[g for g in b.values()if g['natural']['form']==v['form']and g['natural']['task']==v['task']and eligible(g['natural'])]
            assert len(q)==v['valid']
            assert sum(y['off']['first']!=y['natural']['first'] for y in q)==v['off']['flips']
            assert sum(y['off']['label']=='switch'for y in q)==v['off']['labels'].get('switch',0)
        val[tag]=dict(audit=x,results=m,groups=read(p/'map.json'),detail=read(p/'detail.json'))
        runs[tag]=x['run']
        results.extend(lines(p))
    result=dict(phase=4792,runs=runs,n=len(results),atLimit=sum(y['stop']=='limit'for y in results),
        model=val,offline=True,verdict=(R/'verdict.md').read_text('utf8').strip())
    verify='verify'in sys.argv
    if verify:
        assert read(R/'conclusion.json')==result
        assert (R/'case_results.jsonl').read_bytes()==b''.join((R/tag/'case_results.jsonl').read_bytes()for tag in MODELS)
    else:
        assert not (R/'final.json').exists()
        write(R/'conclusion.json',result)
        (R/'case_results.jsonl').write_bytes(b''.join((R/tag/'case_results.jsonl').read_bytes()for tag in MODELS))
    for f in [R/'README.md',atlas/'README.md']:
        for k in re.findall(r'\]\(([^)]+)\)',f.read_text('utf8')):assert (f.parent/k).is_file(),k
    files=sorted(f for f in [*src.glob('p4792*.py'),*R.rglob('*'),*atlas.rglob('*')]if f.is_file()and f!=R/'final.json')
    hashes={str(f.relative_to(ROOT)):sha(f) for f in files};size=sum(f.stat().st_size for f in files)
    if verify:assert read(R/'final.json')['sha256']==hashes
    else:write(R/'final.json',dict(phase=4792,local=time.strftime('%F %T'),bytes=size,sha256=hashes,retained='Local reproduction: discovery scores, fixed materials, execution and audit scripts, native traces, per-token continuations, derived comparisons, examples and atlas. No central submission.'))
    print(len(files),round(size/2**20,2),'MiB',len(results),'paths OK, at limit',result['atLimit'])
if __name__=='__main__':main()
