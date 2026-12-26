"""Local file integrity and numerical checks, not an independent replication."""
from p4654_audit import *
import re
def finish():
    check_write(B,64<<20)
    root=Path(__file__).resolve().parent
    runs={};prev='';pk=[];ram=[];tm=0.
    for file in ['pred','seal']:
        for k,h in read(B/(file+'.json')).items():
            if 'model-'not in k:assert sha(ROOT/k)==h,k
    for z,code in enumerate(['cross','route','mechanism','adjoint'],1):
        for t in tags:
            name=t[0]+str(z);p=B/name
            a=read(p/'plan.json');b=read(p/'phase.json')
            assert a['tag']==t and a['start']>prev and a['seal']==sha(B/'seal.json')
            assert b['pred']==sha(B/'pred.json')
            for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
            for k,h in a['docs'].items():assert sha(B/k)==h,k
            for k in {code,'cross','panel','predict'}:
                f='p4654_'+k+'.py'
                assert b['code'][f]==sha(root/f)
            lines=(p/'progress.log').read_text('utf8')
            prev=lines.splitlines()[-1][:19]
            def vals(pattern):return [float(v)for v in re.findall(pattern,lines)]
            tt=vals(r'elapsed=([\d.]+)s')
            assert 'complete'in lines and max(np.diff(tt))<300
            tm+=tt[-1];pk+=vals(r'peak=([\d.]+)');ram+=vals(r'shared=([\d.]+)')
            err=read(p/'audit.json')['errors']if z==2 else read(p/'errors.json')
            assert max(err.values())<.002
            runs[name]=dict(start=a['start'],end=prev,cmd='tests/gpt5/p4654_'+code+'.py '+t+' '+name,
               peakMiB=max(vals(r'peak=([\d.]+)')),sharedSampleMiB=max(vals(r'shared=([\d.]+)')),
               seconds=tt[-1],maxGap=float(max(np.diff(tt))),checks=err)
    assert tm<10800
    for t in tags:
        d=read(B/(t+'_paths.json'));e=read(B/(t+'_adjoint.json'))
        for k in ('prefix','tail','both'):
            assert abs(d['natural'][k]['Dname'][0]+e['Dname'][k]['total'][0]-1)<.0001
        for k in ['cells','paths','reuse','interval','adjoint']:
            assert (B/(t+'_'+k+'.csv')).stat().st_size>0
    info=dict(offline=True,client=False,prior=sha(O53/'final.json'),seal=sha(B/'seal.json'),prediction=sha(B/'pred.json'),gpu=runs,
       seconds=tm,peak=max(pk),sharedSample=max(ram),host='RTX 5080 CUDA FP32 streamed BF16, device placement defined in p4609_stream.layers, activation bank CPU or CUDA',
       env='D drive workspace TEMP=TMP=tests/gpt5_temp PYTHONPATH=root;tests/gpt5 HF_HUB_OFFLINE=TRANSFORMERS_OFFLINE=1',
       python=r'.\.venv\Scripts\python.exe -B -X utf8 -u',order='panel, predict, cross; inputs.json q1 g1; route; mechanism; adjoint, CPU analyses as inputs available',
       cpu=['tests/gpt5/p4654_'+s+'.py'for s in ['panel','predict','audit','confirm','window','plot','view','tables','seal']]+['tests/gpt5/p4654_'+s+'.py '+t for t in tags for s in ['paths','reuse','adjoint_stats']]+['node tests/gpt5/p4654_view_test.cjs'],
       caveats='Pre-seal window upper-bound shape error corrected before forecast. Only two crossed frames are new. No independent run. P4653 frozen parameters and tag gates. Viewer logic tested only.')
    info['cpu'].append('tests/gpt5/p4654_check.py')
    write(B/'execution.json',info)
    files=[p for p in B.rglob('*')if p.is_file()and p!=B/'final.json']+list(root.glob('p4654_*.*'))
    files+=[root/(s+'.py')for s in ['p4653_panel','p4653_geometry','p4653_select','p4653_learn','p4653_screen','p4651_run','p4651_panel','p4612_base','p4609_panel','p4609_stream','p4469_cuda']]
    val={str(p.relative_to(ROOT)):sha(p)for p in files}
    write(B/'final.json',dict(time=time.strftime('%F %T'),files=val))
    for k,h in read(B/'final.json')['files'].items():assert sha(ROOT/k)==h
    print(len(val),sha(B/'final.json'),sum(p.stat().st_size for p in files),tm,max(pk),max(ram))
if __name__=='__main__':finish()
