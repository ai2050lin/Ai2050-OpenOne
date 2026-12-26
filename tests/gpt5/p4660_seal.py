from p4660_metrics import *
import re
def seal():
    check_write(B,256<<20)
    for f in ['seal','material','forecast']:
        for k,h in read(B/(f+'.json')).items():
            if 'model-' not in k:assert sha(ROOT/k)==h,k
    previous=''
    jobs={}
    for i,script in enumerate(['kv','screen','kv'],1):
        for tag in tags:
            p=check(folder(tag,i))
            plan=read(p/'plan.json')
            phase=read(p/'phase.json')
            assert plan['offline'] and plan['tag']==tag and plan['start']>previous
            assert plan['seal']==sha(B/'seal.json')
            assert phase['proofs'].get('forecast')==(None if i!=3 else sha(B/'forecast.json'))
            for k,h in plan['docs'].items():assert sha(B/k)==h
            for file,h in phase['code'].items():
                original=B/'revisions'/(file+'.txt')
                if file in ('p4660_audit.py','p4660_seal.py'):
                    assert sha(original)==h,file
                else:
                    assert sha(code/file)==h,file
            assert 'p4660_'+script+'.py' in phase['code']
            log=(p/'progress.log').read_text('utf8')
            previous=log.splitlines()[-1][:19]
            def numbers(expr):return [float(z)for z in re.findall(expr,log)]
            elapsed=numbers(r'elapsed=([\d.]+)s')
            assert 'complete'in log and max(np.diff(elapsed))<300
            errors=read(p/'errors.json')
            assert max(errors.values())<.002
            jobs[p.name]=dict(command=f'tests/gpt5/p4660_{script}.py {tag} {p.name}',start=plan['start'],end=previous,
                seconds=elapsed[-1],peak=max(numbers(r'peak=([\d.]+)')),sharedSample=max(numbers(r'shared=([\d.]+)')),errors=errors)
    for tag in tags:
        assert read(B/(tag+'_audit.json'))['arithmeticMax']<1.e-8
        assert len((B/(tag+'_margins.csv')).read_text('utf-8-sig').splitlines())==60*read(B/(tag+'_scope.json'))['main']['targets']+1
    for name in ['tables.md','competition.png','rank.png','README.md']:assert (B/name).stat().st_size>0
    record=dict(offline=True,prior=sha(O59/'final.json'),forecast=sha(B/'forecast.json'),runs=jobs,
      totalSeconds=sum(x['seconds']for x in jobs.values()),peakMiB=max(x['peak'] for x in jobs.values()),
      sharedSampleMiB=max(x['sharedSample']for x in jobs.values()),python=r'.\.venv\Scripts\python.exe -B -X utf8 -u',
      env='PYTHONPATH=root;tests/gpt5 TMP=TEMP=tests/gpt5_temp HF_HUB_OFFLINE=TRANSFORMERS_OFFLINE=1',
      order='tests/gpt5/p4660_<name>.py: base, design, kv qwen q1 / glm g1, panel, screen qwen q2 / glm g2, panel select, predict, kv qwen q3 / glm g3. After relevant runs: metrics, margins, audit, controls, edges, tables, plot, seal.')
    write(B/'execution.json',record)
    src=list(code.glob('p4660_*.py'))+[code/'p4660_names.txt']
    src.extend(ROOT/k for k in read(O59/'final.json')['files'] if k.endswith('.py'))
    files=src+[p for p in B.rglob('*')if p.is_file() and p!=B/'final.json']
    hashes={str(f.relative_to(ROOT)):sha(f)for f in files}
    write(B/'final.json',dict(files=hashes,time=time.strftime('%F %T')))
    for k,h in read(B/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    print(len(hashes),sum(p.stat().st_size for p in files),sha(B/'final.json'),record['totalSeconds'],record['peakMiB'],record['sharedSampleMiB'])
if __name__=='__main__':seal()
