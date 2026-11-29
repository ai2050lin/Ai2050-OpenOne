"""Submit the derived view and verify every object of this CPU-only reanalysis."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from pigment_ph_write import OUT, BASE, PAGE, METHOD, read, save, file_sha
from vaw_state_colour import Client
from readback_produce_state import verify
from close_dual_name_colour import finish

def audit_positions():
    import json
    qs=[json.loads(x) for x in (OUT/'questions.jsonl').read_text('utf8').splitlines()]
    full={(q['noun'],q['frame'],q['ph']):q for q in qs if q['arm']=='full'}
    checks={}
    for name,fr,_ in full:
        a,b=[full[name,fr,ph] for ph in ('7.0','10.1')]
        checks[name+'/'+str(fr)]=dict(lengths=[len(a['input_ids']),len(b['input_ids'])],positions=[a['landmarks'],b['landmarks']])
    save(OUT/'position-audit.json',checks)
    extra='同一材料两种问法中，试液 pH 由 7.0 换到 10.1 时，六对原题都增加一个输入 token，状态末位与回答位置也都后移一位。藏去物名的原题仍在，可以另行控制数值和位置所致的共同偏移。三个材料的两种问法均有正的末层前投影变化，最终高 pH 色词相对于中性参照的投影也均提高；实际自由回答仅指甲花叶第一种问法两端均命中。应进一步比较同 pH 的错配物名、全部拼写变体和位置匹配题。'
    assert len(checks)==6 and all(v['lengths'][1]==v['lengths'][0]+1 and v['positions'][1][1]==v['positions'][0][1]+1 and v['positions'][1][2]==v['positions'][0][2]+1 for v in checks.values())
    report=OUT/'研究结果.md'
    if extra not in report.read_text('utf8'):
        with report.open('a',encoding='utf8') as f:f.write('\n'+extra+'\n')
def submit(token,dest,method,extra_roles,description,scripts):
    client=Client(token_file=token);rid=read(dest/'registration.json')['id']
    assert not read(dest/'browser.json')['errors']
    roles={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','test.py':'script','conclusion.json':'results','output.log':'log',
        PAGE:'derived','研究结果.md':'derived','lookup.json':'derived','browser.json':'reproducibility','view-check.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility','history.json':'reproducibility'}
    roles.update(extra_roles)
    for name in scripts+['pigment_ph_qwen.py','fresh_identity_view.py','fresh_identity_view.html','test_fresh_identity.cjs']:
        shutil.copyfile(ROOT/'tests/gpt5'/name,dest/name);roles[name]='reproducibility'
    save(dest/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in roles.items()]))
    ack=client.submit(rid,dest/'archive-files.json','completed',description)
    assert ack['readback_verified'] and not ack['missing_core_roles']
    done={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(verify,client,dest,a):a['name'] for a in ack['artifacts']}
        for j in as_completed(jobs):done[jobs[j]]=j.result();save(dest/'readback.json',done)
    assert done=={n:file_sha(dest/n) for n in roles}
    found=client.request('/runs?'+urlencode(dict(method=method,limit=8)))
    row=next(x for x in found['items'] if x['id']==rid)
    match=next(x for x in client.preflight(read(dest/'protocol.json'))['matches'] if x['run_id']==rid)
    save(dest/'closeout.json',dict(run=rid,artifacts=len(done),missing=ack['missing_core_roles'],review=ack['evidence_status'],receipt=ack['receipt_sha256'],reason=row['reason'],duplicate=match,work=dest.relative_to(ROOT).as_posix()))

if __name__=='__main__':
    from pigment_ph_specificity import OUT as SPEC, METHOD as SM
    if sys.argv[1]=='submit':
        audit_positions()
        submit(sys.argv[2],OUT,METHOD,{'unit-writes.npz':'evidence','position-audit.json':'reproducibility'},'同题末层 MLP 前残差与写入分差的逐单元复算。',[])
    elif sys.argv[1]=='spec-submit':
        submit(sys.argv[2],SPEC,SM,{'pair-audit.json':'evidence','本轮研究总结.md':'derived'},'同一档案的等长条件对、缺名与错配物名均已核对。',['pigment_ph_write.py'])
    elif sys.argv[1]=='spec-finish':finish(SPEC,SPEC,'3180.2','同一组 pH 数字在三个真实物名上的色词竞争与等长对照',PAGE)
    else:finish(OUT,OUT,'3180.1','改变试液条件的颜色分差：B39 之前的累积、末层全单元写入与舍入核对',PAGE)
