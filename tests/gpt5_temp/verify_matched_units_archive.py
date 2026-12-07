"""Append a CPU replay audit to the frozen run, preserving the original terminal state."""
import os
from pathlib import Path
import shutil
import sys
import numpy as np

root=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path.insert(0,str(root/'tests/gpt5'))
import fixed_colour_matched_units as s


def main():
    loc=s.read(s.OUT/'run-location.json');record=Path(loc['record']);work=Path(s.read(record/'review.json')['scratch'])
    original=s.read(record/'server-receipt.json');run=loc['run_id']
    assert original['run_id']==run and original['readback_verified']
    browser=s.read(work/'browser-recheck.json');assert browser['verified']
    display=s.read(work/'selected-raw.json');matches=s.read(work/'matching.json')
    index,banks=s.read_fields(work);fixed=display['units'];nraw=0
    for r in display['rows']:
        j=index[r['case_id']]
        for selection,raw in [(fixed,r['fixed']),*zip(matches[r['roster']]['panels'],r['controls'],strict=True)]:
            for layer,units in selection.items():
                assert banks[layer][j,units].tolist()==raw[layer]
                nraw+=len(units)
    for key,m in matches.items():
        for layer,stats in m['strata'].items():
            vals=banks[layer][[index[c] for c in m['training_ids']]].astype('float64')
            rms=np.sqrt(np.mean(np.square(vals),axis=0));freq=(np.abs(vals)>=1).mean(axis=0)
            for i,slot in enumerate(stats):
                u=slot['unit']
                ok=(np.abs(freq-freq[u])<=.1)&(rms>=.8*rms[u])&(rms<=1.2*rms[u])
                ok[fixed[layer]]=False
                assert slot['pool']==np.flatnonzero(ok).tolist()
                assert all(ok[p[layer][i]] and len(set(p[layer]))==len(p[layer]) for p in m['panels'])
    note=dict(native_scalar_values_verified=nraw,forecasts=len(display['rows']),rosters=len(matches),browser=browser,
              original_terminal_state='failed',reason='The original Playwright string selector matched the visible one-based label 63 before the requested zero-based option value 63. The follow-up explicitly selected and verified value 63 and compared the IDs and raw values. No change to the page, data, selectors visible to users, model, classifier, rules or thresholds.',
              additional_gpu_seconds=0,verified_original_manifest=original['manifest_sha256'])
    s.save(work/'independent-replay-audit.json',note)
    audit_files=[work/'browser-recheck.json',work/'independent-replay-audit.json']
    for path in (Path(__file__).resolve(),root/'tests/gpt5_temp/verify_matched_replay_after_render.cjs'):
        shutil.copyfile(path,work/path.name);audit_files.append(work/path.name)
    client=s.Client(s.CENTER,token_file=s.TOKEN_FILE);center=s.Center(s.CENTER,s.TOKEN_FILE);s.assert_closed(center)
    current=client.request('/runs/'+run+'/receipt?verify=true')
    remote=client.request('/runs/'+run)
    assert remote['state']=='failed'
    if current['manifest_sha256']==original['manifest_sha256']:
        manifest=s.read(work/'archive-files.json')
        manifest['files'].extend(dict(path=f.name,role='reproducibility',retention='core') for f in audit_files)
        s.save(work/'replay-revision-manifest.json',manifest)
        current=client.submit(run,work/'replay-revision-manifest.json','failed',
              '原采集与预测复算通过。首次页面验收的选择器选错一组，保留初始失败及原日志。修正浏览器测试选择器后，复核全部显示原值和训练匹配池，24 个三维视图通过。科学提名未过门。',original['manifest_sha256'])
    old={a['name']:a['sha256'] for a in original['artifacts']};new={a['name']:a['sha256'] for a in current['artifacts']}
    assert all(new.get(k)==v for k,v in old.items()) and all(new[f.name]==s.file_sha(f) for f in audit_files)
    s.readback(center,s.OUT,run,current);s.save(s.OUT/'server-receipt.json',current)
    for n in ('conclusion.json','case_results.jsonl','matched-3d.html','matching.json','selected-raw.json','browser-recheck.json','independent-replay-audit.json'):
        if not (s.OUT/n).exists():os.link(work/n,s.OUT/n)
    print(run,len(current['artifacts']),nraw,browser['views'],'fresh downloads verified',flush=True)


if __name__=='__main__':main()
