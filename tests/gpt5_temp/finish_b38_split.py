"""Resume only the CPU serializer and attach two independently verifiable archive views."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from green_source_shape_technical import CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,file_sha,read,readback,save
import build_b38_native_view as inspector
import free_alias_b38_split as current


def run(action):
    root=current.OUT;loc=read(root/'run-location.json')
    record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    checked_dir(work,180*2**20,operation='B38冻结评分的CPU序列化恢复')
    frozen=work/'test.py'
    plan=read(work/'protocol.json')
    assert file_sha(frozen)==plan['entrypoint_sha256'] and file_sha(work/'questions.jsonl')==plan['dataset']['questions_file_sha256']
    spec=importlib.util.spec_from_file_location('frozen_b38_alias_write',frozen)
    orig=importlib.util.module_from_spec(spec);spec.loader.exec_module(orig)
    if action=='render':
        tech=read(work/'technical.json');assert all(t['passed'] for t in tech['technical'].values())
        with threadpool_limits(limits=4):
            rows=orig.pair_results(work,orig.lines(work/'questions.jsonl'));panels=orig.score(rows)
        previous=orig.lines(work/'case_results.jsonl')
        assert rows==previous
        def native(v):
            if isinstance(v,np.generic):return v.item()
            raise TypeError(type(v).__name__)
        report=json.loads(json.dumps(tech|dict(panels=panels),default=native,allow_nan=False))
        report['cpu_recovery']='Native capture and all technical gates completed. Frozen scoring reproduced every saved case. Encode NumPy scalar as its native JSON scalar; no new GPU, thresholds or model observations.'
        save(work/'conclusion.json',report)
        lib=current.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
        assert file_sha(orig.VIEW)==plan['analysis']['selection']['dependencies'][orig.VIEW.name]
        chart=orig.VIEW.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
        (work/'replay-3d.html').write_text(chart.replace('__DATA__',json.dumps(rows,ensure_ascii=False).replace('</','<\\/')),encoding='utf8')
        inspector.build(work)
        return
    assert action=='archive'
    check=read(root/'browser-check.json');assert not check['errors'] and len(check['reads'])==16
    for s in ('pilot','cohort'):
        with np.load(work/(s+'-native.npz'),allow_pickle=False) as z:
            ix=dict(zip(zip(z['ids'].tolist(),z['shift'].tolist()),range(len(z['ids']))))
            for r in check['reads']:
                if r['stage']!=s:continue
                indices=[ix[(c,r['shift'])] for c in r['ids']]
                k=r['h']*128+r['u'] if r['k']=='heads' else r['u']
                a,b=orig.old.base.organ.unpack(z[r['k']][indices,k])
                assert r['native']==[a,b,b-a]
    save(work/'browser-check.json',check|dict(independent_numpy_raw_coordinate_check=True))
    client=Client(CENTER,token_file=TOKEN_FILE);ctr=Center(CENTER,TOKEN_FILE);assert_closed(ctr)
    previous=client.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    recorded={r['name']:r['sha256'] for r in previous['artifacts']}
    assert all(recorded[n]==file_sha(work/n) for n in ('pilot-native.npz','cohort-native.npz','case_results.jsonl','test.py','protocol.json','output.log'))
    manifest=read(work/'archive-files.json')
    known={r['path'] for r in manifest['files']}
    artifacts=[('conclusion.json','results'),('replay-3d.html','derived'),('b38-native-3d.html','derived'),('browser-check.json','reproducibility')]
    for script in [Path(__file__),Path(inspector.__file__),inspector.HERE/'b38_native_field_view.html',orig.VIEW]:
        shutil.copyfile(script,work/script.name);artifacts.append((script.name,'script' if script.suffix=='.py' else 'reproducibility'))
    for n,role in artifacts:
        if n not in known:manifest['files'].append(dict(path=n,role=role,retention='core'))
    save(work/'cpu-resumed-manifest.json',manifest)
    rec=client.submit(loc['run_id'],work/'cpu-resumed-manifest.json','failed','原运行的两个GPU阶段通过，最终JSON序列化失败。补回冻结评分和回放，保留运行的原失败状态。',parent_manifest_sha=previous['manifest_sha256'])
    save(root/'server-receipt.json',rec);readback(ctr,root,loc['run_id'],rec)
    print('Verified',len(rec['artifacts']),'artifacts.')


if __name__=='__main__':run(sys.argv[1])
