"""Read back the evidence chain, including the incomplete attempt."""
from p4653_panel import *
import re
def seal():
    check_write(B,20<<20)
    root=Path(__file__).resolve().parent
    log={};last=None;err=[];rel=[]
    for k,h in read(B/'seal.json').items():
        if 'model-'not in k:assert sha(ROOT/k)==h
    for k,h in read(B/'prediction.json').items():assert sha(B/k)==h
    for name in ['q1','g1','q2','q2b','g2b','q3','g3','q4','g4','q5','g5']:
        p=B/name
        plan=read(p/'plan.json')
        assert plan['seal']==sha(B/'seal.json')
        for fn,h in plan['docs'].items():assert sha(B/fn)==h
        script='screen'if name.endswith('1')else ('bind'if name.endswith('4')else 'learn')
        if name.endswith('5'):script='replay'
        code='p4653_'+script+'.py'
        lines=(p/'progress.log').read_text('utf8')
        if name=='q2':
            assert '4.7785044'in (p/'error.log').read_text('utf8')
            assert sha(B/'q2b/learn.npz')==read(p/'duplicate.json')['sha256']
        else:
            assert read(p/'source.json')[code]==sha(root/code)
            for n,h in read(p/'done.json').items():assert sha(p/n)==h
            assert 'complete'in lines
            if script=='learn':
                f=np.load(p/'learn.npz')
                rel.extend(f['err'].tolist())
                err.extend([float(f['base']),float(np.load(p/'cal.npz')['err']),float(np.load(p/'effects.npz')['err'])])
            if script=='bind':err.extend(read(B/(plan['tag']+'_arms.json'))['replay'])
            if script=='replay':
                v=np.load(p/'aligned.npz')
                err.extend([float(v['old']),float(v['base'])])
        def vals(r):return [float(x)for x in re.findall(r,lines)]
        tm=vals(r'elapsed=([\d.]+)s')
        assert max(np.diff(tm))<300
        if last:assert plan['start']>log[last]['lastLog']
        log[name]=dict(start=plan['start'],lastLog=lines.splitlines()[-1][:19],elapsed=tm[-1],progressMaxSec=float(max(np.diff(tm))),peakMiB=max(vals(r'peak=([\d.]+)')),sharedSampleMiB=max(vals(r'shared=([\d.]+)')),rssSampleMiB=max(vals(r'commit=\[(\d+),')),command='tests/gpt5/'+code+' '+plan['tag']+' '+name,status='failed before replay correction'if name=='q2'else 'complete')
        last=name
    duration=sum(v['elapsed']for v in log.values())
    assert duration<10800 and max(err)<.002 and max(rel)<1e-4
    info=dict(offline=True,client=False,snapshot_hashes='seal.json',hardware=read(B/'q1/plan.json')['gpu'],loggedSeconds=duration,
        replayMax=max(err),gradientMax=max(rel),peakMiB=max(v['peakMiB']for v in log.values()),sharedSampleMiB=max(v['sharedSampleMiB']for v in log.values()),
        prefix=r'.\.venv\Scripts\python.exe -B -X utf8 -u',env='TEMP=TMP=tests/gpt5_temp, PYTHONPATH=root;tests/gpt5, HF_HUB_OFFLINE=TRANSFORMERS_OFFLINE=1',
        cwd='repository root',gpu=log,order=['panel','q1 g1','select catalog geometry identity','q2 failed','q2b g2b','turn q2b g2b','predict (seal before test)','q3 g3','q4 g4','CPU analysis after each input available'],
        cpu=['tests/gpt5/p4653_'+s+'.py'for s in ['panel','select','catalog','geometry','identity','predict','window','reader','report','view','seal']]+['tests/gpt5/p4653_'+k+'.py '+(t[0]+j if k=='turn' else t)for t in ['qwen','glm'] for k,j in [('turn','2b'),('turn','3'),('evaluate',''),('boundary',''),('arms','')]]+['node tests/gpt5/p4653_view_test.cjs'],
        caveats='Offline, reused catalogue. q2 failed replay of step 1 due to script checking step 2 in isolation, corrected and replayed as q2b. Runtime sums through last log. No independent rerun. Window and reader controls are exploratory.')
    info['cpu'].extend(['tests/gpt5/p4653_collisions.py','tests/gpt5/p4653_funnel.py'])
    info['order'].extend(['q5 g5 alignment diagnostic repair','arms collisions view report seal'])
    info['caveats']+=' q4/g4 steps.align wrong reduction axis on 3-D logging stack. Use q5/g5 aligned.npz, verified by replay. Learning used 2-D cosine.'
    write(B/'execution.json',info)
    files=[p for p in B.rglob('*')if p.is_file()and p!=B/'final.json']+list(root.glob('p4653_*.py'))+[root/'p4653_view_test.cjs']
    files+= [root/n for n in ['p4651_run.py','p4651_panel.py','p4651_audit.py','p4609_panel.py','p4609_stream.py','p4612_base.py','p4469_cuda.py']]
    d={str(f.relative_to(ROOT)):sha(f)for f in files}
    write(B/'final.json',dict(time=time.strftime('%F %T'),files=d))
    for f,h in read(B/'final.json')['files'].items():assert sha(ROOT/f)==h
    print(info['loggedSeconds'],info['replayMax'],info['gradientMax'],info['peakMiB'],info['sharedSampleMiB'],len(files),sum(f.stat().st_size for f in files),sha(B/'final.json'))
if __name__=='__main__':seal()
