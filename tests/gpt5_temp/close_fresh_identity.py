"""Close both external-reference studies and register each retained server readback."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import urlencode
import gzip,csv,json,re,shutil,sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from fresh_flower_names import D as FLOWER,TRIPLE,USDA,aliases,english
from fresh_bird_identity import D as BIRD,SOURCE,Client,read,save,file_sha
from bird_part_measure import CUES
from close_flower_name_path import memo
from readback_produce_state import verify
from collections import Counter

def flower_outcomes():
    from fresh_identity_view import PAGE
    us=aliases();families={}
    with (USDA/'plantlst.txt').open(encoding='cp1252',errors='replace',newline='') as f:
        for r in csv.DictReader(f):
            if not r['Synonym Symbol']:families[r['Symbol']]=r['Family'].strip()
    candidates={r['taxon']:r for r in read(FLOWER/'species.json')}
    blocked={r['genus'] for r in read(TRIPLE/'panel.json')};cues=set(CUES)|{'lavender','crimson','blood','butter','snow','milk','flame','ruby','carmine','lemon','sulfur','sulphur'}
    cnt=Counter()
    with gzip.open(TRIPLE/'case_results.jsonl.gz','rt',encoding='utf8') as src,gzip.open(FLOWER/'case_results.jsonl.gz','wt',encoding='utf8') as dst:
        for line in src:
            n,reason,refs=json.loads(line);r=candidates.get(n)
            if reason=='eligible' and not r:
                if n.split()[0] in blocked:reason='reserved triple genus'
                elif n not in us or not families.get(us[n]['code']):reason='no unique national common name and family'
                else:
                    a=us[n]['text'];k=english(a);cue=any(s in k.replace(' ','') for s in cues if len(s)>=4) or any(t in cues for t in k.split())
                    reason='vernacular colour or form cue' if not re.fullmatch("[a-zA-Z][a-zA-Z' -]{1,65}",a) or cue else 'known previous prompt name or synonym'
            if not r:cnt[reason]+=1
            dst.write(json.dumps(dict(case_id=n,reason=reason,refs=refs,common=r['name'] if r else None),ensure_ascii=False,separators=(',',':'))+'\n')
    assert dict(cnt)==read(FLOWER/'conclusion.json')['exclusions']

def close(d,token):
    s=read(d/'conclusion.json');rid=s['run'];cl=Client(token_file=token)
    assert not read(d/'browser.json')['errors']
    if d==FLOWER:
        flower_outcomes();shutil.copyfile(TRIPLE/'questions.jsonl.gz',d/'questions.jsonl.gz')
        names={'questions.jsonl.gz':'questions','panel.json':'evidence','species.json':'evidence'};script='fresh_flower_names.py'
    else:
        names={'questions.jsonl':'questions','observations.npz':'evidence','species.jsonl':'derived','exposure-files.json':'reproducibility'};script='fresh_bird_identity.py'
    for n in [script,'fresh_identity_view.py','fresh_identity_view.html','test_fresh_identity.cjs']:
        dest='test.py' if n==script else n;shutil.copyfile(ROOT/'tests/gpt5'/n,d/dest);names[dest]='script' if dest=='test.py' else 'reproducibility'
    names.update({'case_results.jsonl.gz':'case_results','conclusion.json':'results','protocol.json':'protocol','registration.json':'reproducibility','history.json':'reproducibility','preflight.json':'reproducibility','lookup.json':'derived','物品原值-3D.html':'derived','browser.json':'reproducibility','view-check.json':'reproducibility','研究结果.md':'derived','output.log':'log'})
    save(d/'output.log',dict(run=rid,observation_count=s.get('total',s.get('n_photos')),model_forwards=0,scope='Real reference material; endpoint and WordNet/USDA/CUB input provenance in frozen protocol and history.'))
    save(d/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in names.items()]))
    manifest=cl.request('/runs/'+rid+'/receipt?verify=true')['manifest_sha256'] if (d/'server-receipt.json').exists() else ''
    ack=cl.submit(rid,d/'archive-files.json','completed','已保留逐对象参照、筛选理由、家族容量和真实可点选的原值。',manifest)
    assert ack['readback_verified'] and not ack['missing_core_roles']
    done={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(verify,cl,d,a):a['name'] for a in ack['artifacts']}
        for j in as_completed(jobs):done[jobs[j]]=j.result();save(d/'readback.json',done)
    assert done=={k:file_sha(d/k) for k in names}
    record=next(r for r in cl.request('/runs?'+urlencode(dict(method=read(d/'protocol.json')['analysis']['method_version'])))['items'] if r['id']==rid)
    du=next(r for r in cl.preflight(read(d/'protocol.json'))['matches'] if r['run_id']==rid)
    save(d/'closeout.json',dict(run=rid,artifacts=len(done),missing=ack['missing_core_roles'],review=ack['evidence_status'],receipt=ack['receipt_sha256'],reason=record['reason'],duplicate=du))
    print(rid,len(done),'read back',flush=True)

def finish(d,num,title,report,receipt_dir=None):
    receipt_dir=receipt_dir or d
    s=read(receipt_dir/'closeout.json')
    assert all(file_sha(d/n)==h for n,h in read(receipt_dir/'readback.json').items())
    txt=(d/report).read_text('utf8')
    for n in ['物品原值-3D.html','conclusion.json','物种选词-3D.html','case_results.jsonl']:
        txt=txt.replace(']('+n+')','](../../../'+(d/n).relative_to(ROOT).as_posix()+')')
    if receipt_dir!=d:
        overview=(d/'真实物品颜色与选词电路-系统总结.md').relative_to(ROOT).as_posix()
        txt+=f'\n[实物参照、模型表现和已验证的电路总表](../../../{overview})。既有 39 个常见物类的末层绿灰写入证据继续有效，本轮新增 36 种植物的无提示行为和原场，没有新增跨物种因果边。\n'
        txt+='\n执行 fresh_flower_qwen.py freeze、run_routine_test.py（collect）、fresh_flower_review.py、test_fresh_flower_review.cjs 与 close_fresh_identity.py model。浏览器实测全宽残差和 G、U、乘积、原题深链、色标锁定、保留题缺测。\n'
    txt+='\n命令与复核依次为登记冻结协议、执行原始测量、构建来源或原模型回放、运行浏览器点击核对、正式协议提交并逐件下载核对 SHA-256。保留所有反例；本轮仅清理无内容的临时目录。\n'
    memo(num,title,txt,s)
    for sub in ('browser-tmp','tmp/torchinductor_Admin','tmp'):
        f=d/sub
        if f.is_dir() and f.resolve().is_relative_to(d.resolve()) and not any(f.iterdir()):f.rmdir()

if __name__=='__main__':
    if sys.argv[1]=='model':
        from close_flower_name_path import archive
        w=Path(sys.argv[2]).resolve(strict=True)
        assert not read(w/'browser.json')['errors']
        archive(w,FLOWER/'model',{'物种选词-3D.html':'derived','研究结果.md':'derived','真实物品颜色与选词电路-系统总结.md':'derived','browser.json':'reproducibility','view-check.json':'reproducibility','lookup.json':'derived'},['fresh_flower_review.py','fresh_flower_review.html','test_fresh_flower_review.cjs'])
    elif sys.argv[1]=='model-finish':
        w=ROOT/read(FLOWER/'model/closeout.json')['work']
        finish(w,3172,'同属异色与同种异名：无提示英文俗名的真实选词和三处原场','研究结果.md',FLOWER/'model')
    elif sys.argv[1]=='memos':
        finish(BIRD,3170,'新鸟名在固定部位的同属异色容量', '研究结果.md')
        finish(FLOWER,3171,'新英文物种名的多来源花色、别名和整科隔离', '研究结果.md')
    else:close(BIRD if sys.argv[1]=='birds' else FLOWER,sys.argv[2])
