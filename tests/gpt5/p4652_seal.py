"""Local post-run checks. Final manifest deliberately does not include itself."""
from p4652_panel import *
import re
def seal():
    check_write(B,10<<20)
    execution={}
    root=Path(__file__).parent
    for stage in ['q1','g1','q2','g2']:
        p=B/stage
        for n,h in read(p/'done.json').items():assert sha(p/n)==h
        s=read(p/'plan.json')
        assert s['seal']==sha(B/'seal.json')
        run=read(p/'run.json')
        if stage.endswith('1'):assert run['script']==sha(root/'p4652_run.py')
        else:
            assert run['code']==sha(root/'p4652_pair.py')
            assert run['base']==sha(root/'p4652_run.py')
            assert s['docs']['paired.md']==sha(B/'paired.md')
        lines=(p/'progress.log').read_text('utf8')
        def vals(r):return [float(x)for x in re.findall(r,lines)]
        tm=vals(r'elapsed=([\d.]+)s')
        assert 'complete' in lines and max(np.diff(tm))<300
        if execution:assert s['start']>execution[last]['finish']
        q=stage.endswith('1')
        execution[stage]=dict(start=s['start'],finish=lines.splitlines()[-1][:19],elapsed=tm[-1],progressMaxSec=float(max(np.diff(tm))),peakMiB=max(vals(r'peak=([\d.]+)')),sharedSampleMiB=max(vals(r'shared=([\d.]+)')),rssSampleMiB=max(vals(r'commit=\[(\d+),')),command='tests/gpt5/p4652_'+('run'if q else 'pair')+'.py '+s['tag']+' '+stage,
            recompute='embedding, output norm & restricted head, then B0..39 sequential CUDA FP32 from local BF16, B39..0 reverse on new gradient rows only'if q else 'same forward only')
        last=stage
    duration=sum(v['elapsed']for v in execution.values())
    assert duration<10800
    info=dict(offline=True,client=False,snapshot_hashes='seal.json',hardware=read(B/'q1/plan.json')['gpu'],duration=duration,
        prefix=r'.\.venv\Scripts\python.exe -B -X utf8 -u',env='TEMP=TMP=tests/gpt5_temp, PYTHONPATH=root;tests/gpt5, HF_HUB_OFFLINE=TRANSFORMERS_OFFLINE=1',
        prepare='tests/gpt5/p4652_panel.py',gpu=execution,cpu=['tests/gpt5/p4652_'+step+'.py '+tag+suffix for tag in ['qwen','glm']for step,suffix in [('atlas',''),('kernel',''),('audit',' main'),('checks',''),('linear',''),('audit',' pair')]],
        review=['tests/gpt5/p4652_report.py','tests/gpt5/p4652_effects.py','tests/gpt5/p4652_view.py','node tests/gpt5/p4652_view_test.cjs','tests/gpt5/p4652_seal.py'],
        caveats='Offline repeated material. CPU role check originally pointed to role 6 instead of 5, corrected prior to analysis. Pair source checked by name. No independent rerun or external registration.')
    write(B/'execution.json',info)
    files=[p for p in B.rglob('*')if p.is_file()and p!=B/'final.json']+list(root.glob('p4652_*.py'))+[root/'p4652_view_test.cjs']
    files+= [root/n for n in ['p4651_run.py','p4651_control.py','p4651_panel.py','p4651_audit.py','p4609_panel.py','p4609_stream.py','p4612_base.py']]
    d={str(p.relative_to(ROOT)):sha(p)for p in files}
    write(B/'final.json',dict(time=time.strftime('%F %T'),files=d))
    print(info['gpu'],duration,len(files),sum(f.stat().st_size for f in files),sha(B/'final.json'))
if __name__=='__main__':seal()
