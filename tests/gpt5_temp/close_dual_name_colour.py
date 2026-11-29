from research_memo import append_note
from concurrent.futures import ThreadPoolExecutor,as_completed
import shutil,sys
from pathlib import Path
from urllib.parse import urlencode
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from dual_name_identity_colour import D, METHOD, Client, read, save, file_sha
from close_flower_name_path import archive, memo
from readback_produce_state import verify

def close(token,d=D,mineral=False,handbook=False,polarity=False):
    assert not read(d/'browser.json')['errors'];cl=Client(token_file=token);rid=read(d/'conclusion.json')['run']
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results','pairs.jsonl':'evidence','panel.json':'evidence','物品原值-3D.html':'derived','lookup.json':'derived','研究结果.md':'derived','output.log':'log'}
    for n in ['history.json','registration.json','preflight.json','browser.json','view-check.json','validation.json']:roles[n]='reproducibility'
    scripts=['dual_name_identity_colour.py','dual_name_colour_review.py']
    if mineral:
        scripts=['mineral_streak_reference.py','mineral_streak_review.py','dual_name_identity_colour.py']
        del roles['panel.json'];roles.update({'facts.jsonl':'evidence','source.json':'reproducibility'})
    if handbook:
        scripts=['handbook_streak_registry.py','handbook_streak_review.py','mineral_streak_reference.py','dual_name_identity_colour.py']
        roles.update({'source-facts.jsonl':'evidence','frame.json':'reproducibility','field-audit.json':'evidence','物品颜色与选词电路-系统总结.md':'derived'})
    if polarity:
        scripts=['vaw_colour_polarity.py','vaw_colour_report.py','dual_name_identity_colour.py']
        for n in ('pairs.jsonl','panel.json'):del roles[n]
        roles.update({'rankings.json':'evidence','source.json':'reproducibility','LICENSE.md':'reproducibility','物品颜色与选词电路-系统总结.md':'derived'})
    for n in scripts+['fresh_identity_view.py','fresh_identity_view.html','test_fresh_identity.cjs']:
        dest='test.py' if n==scripts[0] else n
        shutil.copyfile(ROOT/'tests/gpt5'/n,d/dest);roles[dest]='script' if dest=='test.py' else 'reproducibility'
    if handbook:
        for src in (ROOT/'tests/gpt5'/scripts[0],ROOT/'tests/gpt5_temp/handbook_streak_intake.py'):
            shutil.copyfile(src,d/src.name);roles[src.name]='reproducibility'
    if polarity:
        shutil.copyfile(ROOT/'tests/gpt5'/scripts[0],d/scripts[0]);roles[scripts[0]]='reproducibility'
    save(d/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in roles.items()]))
    note='同一照片实例内的明确肯定色与否定色，逐题重算、对照、反例和三维回放已核对。' if polarity else '真实来源、原始参照字段、配对容量、排除原因与三维回放已逐项核对。'
    ack=cl.submit(rid,d/'archive-files.json','completed',note)
    assert ack['readback_verified'] and not ack['missing_core_roles']
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(verify,cl,d,a):a['name'] for a in ack['artifacts']};done={}
        for j in as_completed(jobs):done[jobs[j]]=j.result();save(d/'readback.json',done)
    assert done=={n:file_sha(d/n) for n in roles}
    proto=read(d/'protocol.json')
    row=next(x for x in cl.request('/runs?'+urlencode(dict(method=proto['analysis']['method_version'])))['items'] if x['id']==rid)
    match=next(x for x in cl.preflight(proto)['matches'] if x['run_id']==rid)
    save(d/'closeout.json',dict(run=rid,artifacts=len(done),missing=ack['missing_core_roles'],review=ack['evidence_status'],receipt=ack['receipt_sha256'],reason=row['reason'],duplicate=match))
    print(rid,len(done),'read back',flush=True)

def finish(folder,w,num,title,page):
    assert all(file_sha(w/n)==h for n,h in read(folder/'readback.json').items())
    report=(w/'研究结果.md').read_text(encoding='utf8')
    for n in [page,'case_results.jsonl','LICENSE.md']:report=report.replace(']('+n+')','](../../../'+(w/n).relative_to(ROOT).as_posix()+')')
    report+='\n核对流程：冻结登记，运行，复算逐题或逐组证据，浏览器测试原值和空状态，中心提交与逐件读回。保留争议、例外和冻结门未过的数据。\n'
    memo(num,title,report,read(folder/'closeout.json'))
    for sub in ('browser-tmp','tmp/torchinductor_Admin','tmp'):
        f=w/sub
        if f.is_dir() and f.resolve().is_relative_to(w.resolve()) and not any(f.iterdir()):f.rmdir()

if __name__=='__main__':
    if sys.argv[1]=='close':close(sys.argv[2])
    elif sys.argv[1]=='polarity-close':
        from vaw_colour_polarity import OUT
        close(sys.argv[2],OUT,polarity=True)
    elif sys.argv[1]=='polarity-finish':
        from vaw_colour_polarity import OUT
        finish(OUT,OUT,3177,'物名能排除照片中明确没有的颜色吗：同实例正负标注与原模型排序','物品原值-3D.html')
        day=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M')
        note=f"\n### Phase 3177 复核入口 [{day}]\n\n[累计研究报告](../../../tests/gpt5/result/vaw_colour_polarity_v1/物品颜色与选词电路-系统总结.md) · [VAW 作者研究许可](../../../tests/gpt5/result/vaw_colour_polarity_v1/LICENSE.md) · [末层等幅干预回放](../../../tests/gpt5/result/photo_colour_random_readout_v1/原生选词与等幅干预-3D.html)\n\n执行 vaw_colour_polarity.py register、collect，vaw_colour_report.py，test_fresh_identity.cjs 及 close_dual_name_colour.py polarity-close、polarity-finish。复算 17,952 个配对评分及 8,976 个首选色标记。校准与测试原标注文件保留给同实例非颜色状态的后续查重与复用；两份合计 41,583,398 字节。中心依照许可保存来源版本、哈希、衍生标签及分数。原始 PDF 只在内存核对。本轮未改线上程序。\n"
        append_note(note, '### Phase 3177 复核入口')
    elif sys.argv[1]=='handbook-close':
        from handbook_streak_registry import OUT
        close(sys.argv[2],OUT,handbook=True)
    elif sys.argv[1]=='handbook-finish':
        from handbook_streak_registry import OUT
        finish(OUT,OUT,3176,'同结构矿物的表面色与条痕分离，以及真实物品到颜色词的证据范围','物品原值-3D.html')
    elif sys.argv[1]=='mineral-close':
        from mineral_streak_reference import OUT
        close(sys.argv[2],OUT,True)
    elif sys.argv[1]=='mineral-finish':
        from mineral_streak_reference import OUT
        finish(OUT,OUT,3175,'矿物表面与粉末条痕：实物身份条件和同结构组配对容量','物品原值-3D.html')
    elif sys.argv[1]=='finish':finish(D,D,3173,'双真名的同类异色四名称对照：逐物种与照片词义的材料容量','物品原值-3D.html')
    elif sys.argv[1]=='model':
        w=Path(sys.argv[2]).resolve(strict=True);assert not read(w/'browser.json')['errors']
        archive(w,D/'model',{'物种选词-3D.html':'derived','研究结果.md':'derived','browser.json':'reproducibility','view-check.json':'reproducibility','lookup.json':'derived'},['dual_name_qwen_review.py','fresh_flower_review.py','fresh_flower_review.html','test_fresh_flower_review.cjs'])
    elif sys.argv[1]=='model-finish':
        w=ROOT/read(D/'model/closeout.json')['work'];finish(D/'model',w,3174,'同一真实植物的两种名称能否保持正确花色：按科隔离的自然作答','物种选词-3D.html')
    elif sys.argv[1]=='alias-note':
        ack=read(D/'model/closeout.json');w=ROOT/ack['work'];manifest=read(D/'model/readback.json')
        assert file_sha(w/'研究结果.md')==manifest['研究结果.md'] and 'saffron 仍可能提示黄色' in (w/'研究结果.md').read_text(encoding='utf8')
        date=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M')
        note=f"\n### Phase 3174 报告补记 [{date}]\n\n题面排除了十一种显式基本色词，某些俗名仍暗示颜色，例如 false saffron 中的 saffron。该例的原始作答与预注册评分全部保留，报告补充这一替代解释。修订后的报告与复核脚本已由同一运行重新归档读回，其余原场与数值未变。现行回执 {ack['receipt']}。\n"
        append_note(note, '### Phase 3174 报告补记')
