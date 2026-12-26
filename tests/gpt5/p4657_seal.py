"""Check run order, original seals and reproducibility package. No network."""
from p4657_stats import *
import re,sys
def finish():
    check_write(B,64<<20)
    root=Path(__file__).resolve().parent
    runs={};prev='';pk=[];ram=[];tm=0.
    for file in ['doseplan','forecast','seal']:
        for k,h in read(B/(file+'.json')).items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
    for z,code in enumerate(['early','capture','rescue','dose'],1):
        for t in tags:
            name=t[0]+str(z);p=B/name
            a=read(p/'plan.json');b=read(p/'phase.json')
            assert a['tag']==t and a['start']>prev and a['seal']==sha(B/'seal.json') and a['offline']
            assert b['pred']==(sha(B/'forecast.json')if z>1 else None)
            for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
            for k,h in a['docs'].items():assert sha(B/k)==h,k
            parts={code,'early','panel'}
            if z>1:parts.add('predict')
            if z==3:parts.add('parts')
            if z==4:
                parts.add('doseplan')
                assert read(p/'extra.json')['seal']==sha(B/'doseplan.json')
            for k in parts:
                fn='p4657_'+k+'.py'
                assert b['code'][fn]==sha(root/fn),fn
            lines=(p/'progress.log').read_text('utf8')
            prev=lines.splitlines()[-1][:19]
            def vals(pattern):return [float(v)for v in re.findall(pattern,lines)]
            tt=vals(r'elapsed=([\d.]+)s')
            assert 'complete'in lines and max(np.diff(tt))<300
            tm+=tt[-1];pk+=vals(r'peak=([\d.]+)');ram+=vals(r'shared=([\d.]+)')
            err=read(p/'errors.json')
            assert max(err.values())<.002
            runs[name]=dict(start=a['start'],end=prev,cmd='tests/gpt5/p4657_'+code+'.py '+t+' '+name,
               peakMiB=max(vals(r'peak=([\d.]+)')),sharedSampleMiB=max(vals(r'shared=([\d.]+)')),
               seconds=tt[-1],maxGap=float(max(np.diff(tt))),checks=err)
    assert tm<10800
    for t in tags:
        assert len((B/(t+'_items.csv')).read_text('utf-8-sig').splitlines())==409
        assert max(read(B/(t+'_audit.json')).values())<.002
        assert len(read(B/(t+'_bridge.json')))==8
    for f0 in ['results.png','checks.png','tables.md','README.md']:
        assert (B/f0).stat().st_size>0
    info=dict(offline=True,client=False,prior=sha(O56/'final.json'),seal=sha(B/'seal.json'),prediction=sha(B/'forecast.json'),gpu=runs,
       seconds=tm,peak=max(pk),sharedSample=max(ram),host='RTX 5080 CUDA FP32 streamed BF16. Run metadata under each plan.json',
       env='D drive workspace TEMP=TMP=tests/gpt5_temp PYTHONPATH=root;tests/gpt5 HF_HUB_OFFLINE=TRANSFORMERS_OFFLINE=1',
       python=r'.\.venv\Scripts\python.exe -B -X utf8 -u',order='panel, early q1 g1, predict, capture q2 g2, rescue q3 g3, doseplan, dose q4 g4. CPU analyses as inputs available',
       cpu=['tests/gpt5/p4657_'+a+'.py'for a in ['base','panel','predict','stats','audit','bridge','doseplan','dosestats','plot','tables','seal']],
       caveats='Local. Legacy P4656 and expanded matched daily and botanical panels. Prior corpus exposure. No transfer claims for unqualified pairs. Bridge exploratory.')
    write(B/'execution.json',info)
    files=[p for p in B.rglob('*')if p.is_file()and p!=B/'final.json']+list(root.glob('p4657_*.py'))
    files+=[root/'p4657_names.txt',root/'p4656_early.py',root/'p4656_predict.py',root/'p4656_panel.py']
    files+=[root/(s+'.py')for s in ['p4655_panel','p4655_cal','p4655_local','p4654_panel','p4654_paths','p4654_predict','p4654_audit','p4653_panel','p4653_geometry','p4653_select','p4653_learn','p4653_screen','p4651_run','p4651_panel','p4612_base','p4609_panel','p4609_stream','p4469_cuda']]
    val={str(p.relative_to(ROOT)):sha(p)for p in files}
    write(B/'final.json',dict(time=time.strftime('%F %T'),files=val))
    for k,h in read(B/'final.json')['files'].items():assert sha(ROOT/k)==h
    print(len(val),sha(B/'final.json'),sum(p.stat().st_size for p in files),tm,max(pk),max(ram))
if __name__=='__main__':finish()
