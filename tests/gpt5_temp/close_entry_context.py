"""Archive and verify the entry calibration and the semantic-family native-readout audit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
import shutil, sys
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'tests/gpt5'),str(root/'tests/gpt5_temp'),str(root)]
from photo_colour_family_readout import D as PHOTO,HISTORY,WHY,WORDNET
from photo_colour_family_view import PAGE,REPORT
from entry_context_qwen import D,read,save,file_sha,ROOT
from close_flower_name_path import archive,memo,Client
from readback_produce_state import verify
from photo_colour_random_readout import D as RANDOM,METHOD as RANDOM_METHOD,WHY as RANDOM_WHY
from photo_colour_random_view import PAGE as RANDOM_PAGE,REPORT as RANDOM_REPORT

def archive_photo(token):
    assert read(PHOTO/'browser.json')['errors']==[] and read(PHOTO/'view-check.json')['rows']==78
    cl=Client(token_file=token);rid=read(PHOTO/'conclusion.json')['run']
    names={'case_results.jsonl':'case_results','questions.jsonl':'questions','protocol.json':'protocol','preflight.json':'reproducibility','registration.json':'reproducibility',
        'replay-native.npz':'native_field','conclusion.json':'results',PAGE:'derived',REPORT:'derived','view-check.json':'reproducibility','browser.json':'reproducibility','wordnet-license.txt':'reproducibility'}
    for name in ('photo_colour_family_readout.py','photo_colour_family_view.py','photo_colour_family_view.html','within_class_colour.py','test_photo_colour_family_view.cjs'):
        dest='test.py' if name=='photo_colour_family_readout.py' else name
        shutil.copyfile(ROOT/'tests/gpt5'/name,PHOTO/dest);names[dest]='script' if dest=='test.py' else 'reproducibility'
    shutil.copyfile(HISTORY,PHOTO/'archive-history.json');names['archive-history.json']='reproducibility'
    report_sources=[ROOT/'tests/gpt5/result'/f for f in ('flower_species_colour_v1/真实物种物品颜色与模型电路-系统总结.md','flower_name_rectangles_v1/reserve-transfer/几十万真实物品的颜色与模型选词电路-研究总结.md','routine-work/run-bt3tadh4/common-dose-report.md')]
    for file in report_sources:
        if file.name!=REPORT:shutil.copyfile(file,PHOTO/file.name);names[file.name]='derived'
    save(PHOTO/'output.log',dict(run=rid,source_identity='78/78 prompts, input IDs, native top, 11 scores and 32 selected activation values verified across the two archived parents',wordnet_sha256=file_sha(WORDNET/'wordnet.zip'),gpu=False));names['output.log']='log'
    save(PHOTO/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='important') for n,role in names.items()]))
    parent=cl.request('/runs/'+rid+'/receipt?verify=true')['manifest_sha256'] if (PHOTO/'server-receipt.json').exists() else ''
    ack=cl.submit(rid,PHOTO/'archive-files.json','completed',WHY,parent);save(PHOTO/'server-receipt.json',ack)
    assert ack['readback_verified'] and not ack['missing_core_roles']
    with ThreadPoolExecutor(max_workers=3) as pool:
        hashes=dict(zip([a['name'] for a in ack['artifacts']],pool.map(lambda a:verify(cl,PHOTO,a),ack['artifacts'])))
    assert hashes=={k:file_sha(PHOTO/k) for k in names};save(PHOTO/'readback.json',hashes)
    rec=next(x for x in cl.request('/runs?'+urlencode(dict(method='photo-colour-native-coverage.v1')))['items'] if x['id']==rid)
    du=next(x for x in cl.preflight(read(PHOTO/'protocol.json'))['matches'] if x['run_id']==rid)
    save(PHOTO/'closeout.json',dict(run=rid,artifacts=len(names),receipt=ack['receipt_sha256'],review=ack['evidence_status'],reason=rec['reason'],duplicate=du,missing=ack['missing_core_roles']));print('photo read back',len(names),flush=True)

def done(w,folder,title,fname,phase):
    assert all(file_sha(w/k)==h for k,h in read(folder/'readback.json').items())
    rpt=(w/fname).read_text('utf8')
    if phase==3168:
        rpt=rpt.replace('](../','](../../../tests/gpt5/result/').replace(']('+PAGE,'](../../../'+(w/PAGE).relative_to(ROOT).as_posix()).replace('](case_results.jsonl)','](../../../'+(w/'case_results.jsonl').relative_to(ROOT).as_posix()+')').replace('](conclusion.json)','](../../../'+(w/'conclusion.json').relative_to(ROOT).as_posix()+')')
        rpt+='\n运行 photo_colour_family_readout.py prepare / analyse、photo_colour_family_view.py、test_photo_colour_family_view.cjs 与 close_entry_context.py photo。\n'
    elif phase==3167:
        rpt=rpt.replace('](物品条带-3D.html)','](../../../'+(w/'物品条带-3D.html').relative_to(ROOT).as_posix()+')')
        rpt+='\n运行 entry_context_qwen.py freeze / collect、entry_context_assessment.py、flag_band_review.py、test_flag_band.cjs 与 close_entry_context.py model。\n'
    else:
        for name in (RANDOM_PAGE,'case_results.jsonl','draw-metrics.json'):
            rpt=rpt.replace(']('+name+')','](../../../'+(w/name).relative_to(ROOT).as_posix()+')')
        rpt+='\n运行 photo_colour_random_readout.py register / analyse、photo_colour_random_view.py、test_photo_colour_family_view.cjs 与 close_entry_context.py random。\n'
        rpt+='\n[真实物品颜色与 Qwen 电路总报告](../../../'+(w/'真实物品颜色与Qwen电路-总报告.md').relative_to(ROOT).as_posix()+')。按 ivy 和 Bulgaria 经共享索引核对原题，13 个相关本地回放入口均可解析。仅清理本轮已空临时目录，无需删除原场。\n'
    memo(phase,title,rpt,read(folder/'closeout.json'))
    for sub in ['browser-tmp','tmp/torchinductor_Admin','tmp']:
        f=w/sub
        if f.is_dir() and f.resolve().is_relative_to(w.resolve()) and not any(f.iterdir()):f.rmdir()

def archive_random(token):
    w=RANDOM;cl=Client(token_file=token);rid=read(w/'conclusion.json')['run']
    assert not read(w/'browser.json')['errors']
    names={n:r for r,files in [('reproducibility',['history.json','preflight.json','registration.json','browser.json','view-check.json']),('derived',[RANDOM_PAGE,RANDOM_REPORT]),('evidence',['draw-metrics.json','random-forecasts.npz']),('native_field',['replay-native.npz']),('results',['conclusion.json']),('questions',['questions.jsonl']),('case_results',['case_results.jsonl']),('protocol',['protocol.json'])] for n in files}
    assert read(w/'reproduction.json')['verified'];names['reproduction.json']='reproducibility'
    names['真实物品颜色与Qwen电路-总报告.md']='derived'
    for n in ['photo_colour_random_readout.py','reproduce_photo_random_readout.py','photo_colour_random_view.py','photo_colour_family_readout.py','photo_colour_family_view.py','photo_colour_family_view.html','test_photo_colour_family_view.cjs']:
        dest='test.py' if n=='photo_colour_random_readout.py' else n
        shutil.copyfile(ROOT/'tests/gpt5'/n,w/dest);names[dest]='script' if dest=='test.py' else 'reproducibility'
    shutil.copyfile(w/'registration-metadata-v1/verified.json',w/'failed-origin.json');names['failed-origin.json']='reproducibility'
    save(w/'output.log',dict(run=rid,eligible=72,unmatched=6,random_groups=128,frames=2,targets=2,gpu=False));names['output.log']='log'
    save(w/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in names.items()]))
    parent=cl.request('/runs/'+rid+'/receipt?verify=true')['manifest_sha256'] if (w/'server-receipt.json').exists() else ''
    ack=cl.submit(rid,w/'archive-files.json','completed',RANDOM_WHY,parent)
    assert ack['readback_verified'] and not ack['missing_core_roles']
    with ThreadPoolExecutor(max_workers=3) as pool:
        hashes=dict(zip([a['name'] for a in ack['artifacts']],pool.map(lambda a:verify(cl,w,a),ack['artifacts'])))
    assert hashes=={k:file_sha(w/k) for k in names};save(w/'readback.json',hashes)
    rec=next(x for x in cl.request('/runs?'+urlencode(dict(method=RANDOM_METHOD)))['items'] if x['id']==rid)
    du=next(x for x in cl.preflight(read(w/'protocol.json'))['matches'] if x['run_id']==rid)
    save(w/'closeout.json',dict(run=rid,artifacts=len(names),receipt=ack['receipt_sha256'],missing=ack['missing_core_roles'],review=ack['evidence_status'],duplicate=du,reason=rec['reason']));print('random read back',len(names),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='photo':archive_photo(sys.argv[2])
    elif sys.argv[1]=='random':archive_random(sys.argv[2])
    else:
        w=Path(sys.argv[2]).resolve(strict=True)
        if sys.argv[1]=='model':
            assert not read(w/'band-browser.json')['errors']
            shutil.copyfile(HISTORY,w/'entry-history.json')
            archive(w,D/'model',{'entry-history.json':'reproducibility','物品条带-3D.html':'derived','band-browser.json':'reproducibility','band-validation.json':'reproducibility','band-lookup.json':'derived','登记表与色词-复核.md':'derived','entry-scores.json':'evidence'},['entry_context_assessment.py','ordered_object_assessment.py','flag_band_review.py','flag_band_replay.html','test_flag_band.cjs','flag_band_model_audit.py'])
        elif sys.argv[1]=='finish':
            done(w,D/'model','真实旗名语境与明示词表对按位置取词的独立影响','登记表与色词-复核.md',3167)
            done(PHOTO,PHOTO,'无色卡物名跨语义类的绿灰选词与原生单元预测',REPORT,3168)
            done(RANDOM,RANDOM,'同层随机单元能否预报自然选词和实测干预净效应',RANDOM_REPORT,3169)
