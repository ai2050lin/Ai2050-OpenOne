from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,shutil,sys
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp')]
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha
from readback_produce_state import verify
from close_flower_name_path import memo,archive
D=ROOT/'tests/gpt5/result/flag_corner_identity_v1/diagonal-parts'
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines()]

def reference():
    s=read(D/'reference-results.json');a,b=[s['gates'][k] for k in ('discovery','confirm')];raw=rows(D/'reference-cases.jsonl')
    report=f"""# 同一面旗的两个角能否各自取得可信参照？

UCI 的 1986 年原始资料第 30 列名为 botright，文字解释却写左下。接受两个下角同色且均与该列相符，原几何发现组只有 1 面旗的左上和右下确实异色，另有 35 面同色；确认组为 36 面异色，11 面同色。这个分组曾针对单角和近似图样配平，无法直接用于检验同一物品的部位效应。

本次中心已先查重。保留原始 112 个身份及分组，用《世界概况》原图与 Flagpedia 图样对照。MIT 保存的索引可以读取，原图链接返回 404。核实第二份固定于 2012 年的原版图册目录、出版名称、文件名和每件 Git 对象哈希后取得 {s['downloaded']} 件图。比较每一角两条轴 1%–4% 处交叉形成的 49 个原始像素；Flagpedia 角外沿 0%–3% 的读数也要一致。单点取色要求整组不透明且全部归入同一基本色。保留图案年代、法定版本和两个出版者可能共用设计来源的限制。测量的是平面图样，未取实际织物的光谱。

|材料|同一旗对角异色|独立异色设计组|实际颜色数|对角同色|
|---|---:|---:|---:|---:|
|发现|{a['different']}|{a['different_groups']}|{a['hues']}|{a['same']}|
|确认|{b['different']}|{b['different_groups']}|{b['hues']}|{b['same']}|

发展到物品颜色机制时，要测两处都能答对以及换错部位会损失多少。只看其中一角，即使答对也可能只反映旗面的常见颜色。两个图样让这道题具备检验条件；神经元的责任须另用原模型的行为、等幅干预和恢复检验。"""
    for r in raw:
        if r['missing']:report+='\n\n'+r['name']+'：'+', '.join(r['missing'])+'。'
    report+='\n\n[UCI 原始字段](https://archive.ics.uci.edu/dataset/40/flags) · [2012 年出版图册保存本](https://github.com/la-sangliere/worldex-2012/tree/c312bd8413913dfae71bfd895330415cd21824bb) · [逐旗双角原像素](双角-参照-3D.html)\n'
    (D/'双角参照核验.md').write_text(report,encoding='utf8')
    with ZipFile(D/'factbook-originals.zip','w',ZIP_DEFLATED) as z:
        for f in sorted((D/'factbook').glob('*.gif')):z.write(f,f.name)
    with ZipFile(D/'reference-repro.zip','w',ZIP_DEFLATED) as z:
        for n in ('flag_diagonal_reference.py','flag_diagonal_parts.py','flag_corner_material.py','flag_diagonal_mirror.py','flag_diagonal_review.py','flag_corner_replay.html','test_flag_diagonal.cjs'):z.write(ROOT/'tests/gpt5'/n,n)
    for src,dst in [('reference-cases.jsonl','case_results.jsonl'),('reference-results.json','conclusion.json'),('reference-protocol.json','protocol.json'),('source-questions.jsonl','questions.jsonl')]:shutil.copyfile(D/src,D/dst)
    shutil.copyfile(ROOT/'tests/gpt5/flag_diagonal_reference.py',D/'test.py')
    save(D/'reference-log.json',dict(mirror='Original MIT image HTTP 404. Versioned 2012 image resolved by published name/file + commit and git blob SHA1; public API rate limit recovered with git fetch --filter=blob:none.',frozen=read(D/'reference-registration.json')['id'],views=read(D/'diagonal-browser.json')))
    art={'test.py':'script','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol','reference-log.json':'log','reference-repro.zip':'reproducibility','source-amendment.json':'reproducibility','historical-search.json':'reproducibility','reference-preflight.json':'reproducibility','reference-registration.json':'reproducibility','both-corners.jsonl':'evidence','factbook-index.html':'evidence','factbook-2012-index.html':'evidence','factbook-originals.zip':'evidence','plan.json':'evidence','双角参照核验.md':'derived','双角-参照-3D.html':'derived','diagonal-validation.json':'reproducibility','diagonal-browser.json':'reproducibility','diagonal-index.json':'derived'}
    save(D/'reference-manifest.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=k,retention='important') for n,k in art.items()]))
def submit_ref(token):
    c=Client(token_file=token);s=read(D/'reference-results.json');rid=s['run'];m=read(D/'reference-manifest.json')
    a=c.submit(rid,D/'reference-manifest.json','completed','保留字段方位冲突和两阶段材料门，核对有方向的第三份出版图册坐标。')
    assert a['readback_verified'] and not a['missing_core_roles']
    with ThreadPoolExecutor(max_workers=4) as ex:
        hashes={j['name']:v for j,v in zip(a['artifacts'],ex.map(lambda t:verify(c,D,t),a['artifacts']))}
    assert hashes=={f['path']:file_sha(D/f['path']) for f in m['files']};save(D/'reference-readback.json',hashes)
    pr=read(D/'reference-protocol.json');assert any(x['id']==rid for x in c.request('/runs?'+urlencode(dict(method=pr['analysis']['method_version'])))['items'])
    du=next(x for x in c.preflight(pr)['matches'] if x['run_id']==rid)
    save(D/'reference-closeout.json',dict(run=rid,receipt=a['receipt_sha256'],review=a['evidence_status'],artifacts=len(hashes),missing=a['missing_core_roles'],dedup=du))
def finish_ref():
    assert all(file_sha(D/k)==v for k,v in read(D/'reference-readback.json').items())
    memo(3161,'核对原始旗色字段的左右歧义及两份实物图样的双角参照',(D/'双角参照核验.md').read_text('utf8').replace('(双角-参照-3D.html)','(../../../'+(D/'双角-参照-3D.html').relative_to(ROOT).as_posix()+')'),read(D/'reference-closeout.json'))
def model_submit(w):
    s=read(w/'conclusion.json');v=read(w/'diagonal-validation.json')
    assert not read(w/'diagonal-browser.json')['errors'] and v['native_values']==s['observed']*3*17408
    extras={'双角-模型-3D.html':'derived','diagonal-index.json':'derived','diagonal-validation.json':'reproducibility','diagonal-browser.json':'reproducibility','同一物品两个角如何选色.md':'derived','paired-audit.json':'results'}
    archive(w,D/'model',extras,['flag_diagonal_review.py','flag_corner_replay.html','test_flag_diagonal.cjs','flag_part_model_audit.py'])
def finish_model(w):
    d=D/'model';ack=read(d/'closeout.json')
    assert all(file_sha(w/k)==v for k,v in read(d/'readback.json').items())
    (d/'diagonal-index.json').write_bytes((w/'diagonal-index.json').read_bytes());v=read(w/'diagonal-validation.json');v['file']=str(w/v['file']);save(d/'diagonal-validation.json',v)
    text=(w/'同一物品两个角如何选色.md').read_text('utf8').replace('(双角-模型-3D.html','(../../../'+(w/'双角-模型-3D.html').relative_to(ROOT).as_posix())
    memo(3162,'同一实物只改变所问角落：原生 Qwen3-14B 的异色识别与同色对照',text+'\n\n运行 flag_part_colour_qwen.py freeze 和官方 run_routine_test.py collect，flag_part_model_audit.py 核对完整作答和评分，flag_diagonal_review.py 与 test_flag_diagonal.cjs 复核图中同一原题的输入、位置、两份像素与末层原值。',ack)
    for path in (w/'browser-tmp',w/'tmp',D/'browser-tmp'):
        if path.is_dir() and path.resolve().parent in (w.resolve(),D.resolve()) and not any(path.iterdir()):path.rmdir()
if __name__=='__main__':
    if sys.argv[1]=='ref':reference()
    elif sys.argv[1]=='submit-ref':submit_ref(sys.argv[2])
    elif sys.argv[1]=='finish-ref':finish_ref()
    elif sys.argv[1]=='submit-model':model_submit(Path(sys.argv[2]).resolve(strict=True))
    elif sys.argv[1]=='finish-model':finish_model(Path(sys.argv[2]).resolve(strict=True))
