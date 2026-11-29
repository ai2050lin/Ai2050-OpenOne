from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
import json,sys,shutil
root=Path(__file__).resolve().parents[2];sys.path[:0]=[str(root),str(root/'tests/gpt5'),str(root/'tests/gpt5_temp')]
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha
from readback_produce_state import verify
from close_flower_name_path import memo,archive

D=root/'tests/gpt5/result/flag_band_order_v1'
def read(p):return json.loads(p.read_bytes())
def prepare():
    s=read(D/'conclusion.json');pan=s['panels'];rs=[json.loads(l) for l in (D/'case_results.jsonl').read_bytes().splitlines()]
    msg=['# 哪些真实旗面可以检验颜色次序和单个条带？','',f'在 {s["raw"]} 个图册条目中，{s["admitted"]} 项同时有可明确解析的 2012 年文字方位、两个或三个条带色名、与定版原图一致的条带次序和边界。CIA 原文字段 2081 与已固定的原版文件 Git 对象完全一致；图片来自另一份定版 Flagpedia 图册。颜色参照针对这两个版本的图样。','',
         '沿条带法向逐行或逐列扫过原图，统计横断线上每一种基本颜色的像素比例。先取各横断线首位颜色，再按连续区间分出条带。各条带至少占轴长 12%，平均横断线支持率至少 72%；文字说等宽时，边界距 k/N 不超过轴长 4%。例如中央徽记可以占用若干像素而不改变底色，将非均一图形及有徽记的文字标注另存。每带提供 49 个可点的原始 RGBA 坐标，全部横断计数在逐物记录内。','',
         '|材料|旗面|几何家族|不同色序|横条 / 竖条|原来已测过名字|','|---|---:|---:|---:|---:|---:|']
    for st,g in pan.items():msg.append(f"|{st}|{g['n']}|{g['families']}|{g['ordered_patterns']}|{g['axes']['horizontal']} / {g['axes']['vertical']}|{g['exposed']}|")
    msg+=['','已暴露家族可以用来调试读出。两组各有 6 个家族的原始跨形状条件未过。38 面预留旗的 19 组能另外预先切分成彼此独立的面板，尚要复查全部已测图样的近邻和历史分组。重复问法、同一图形换色均不增加独立家族。', '',
        '法国在给定的全横断扫描下出现额外的狭窄基本色区间，未进入本轮模型材料。美国、英国等没有满足该解析规则。规则未覆盖的旗保留原文和原因，不推断模型行为或颜色知识。','',
        '[2012 年文字字段](https://github.com/la-sangliere/worldex-2012/blob/c312bd8413913dfae71bfd895330415cd21824bb/fields/2081.html) · [定版图样来源](https://flagpedia.net/download/images) · [条带原像素 3D](物品条带-3D.html)']
    (D/'原图与条带顺序.md').write_text('\n'.join(msg)+'\n',encoding='utf8')
    save(D/'output.log',dict(complete=True,files=read(D/'band-browser.json'),source=s['run'],missing=s['missing']))
    shutil.copyfile(root/'tests/gpt5/flag_band_sources.py',D/'test.py')
    with ZipFile(D/'replay-code.zip','w',ZIP_DEFLATED) as z:
        for n in ('flag_band_sources.py','flag_band_review.py','flag_band_replay.html','test_flag_band.cjs','flag_corner_material.py'):z.write(root/'tests/gpt5'/n,n)
    files={'test.py':'script','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','output.log':'log','protocol.json':'protocol','history.json':'reproducibility','field-2081.html':'evidence','preflight.json':'reproducibility','registration.json':'reproducibility','replay-code.zip':'reproducibility','原图与条带顺序.md':'derived','物品条带-3D.html':'derived','band-browser.json':'reproducibility','band-validation.json':'reproducibility','band-lookup.json':'derived'}
    save(D/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=k,retention='important') for n,k in files.items()]))
def send(token):
    c=Client(token_file=token);rid=read(D/'conclusion.json')['run'];a=c.submit(rid,D/'archive-files.json','completed','原始文字及图样配准；保存所有完整条带、低支持及边界不符原因。')
    assert a['readback_verified'] and not a['missing_core_roles']
    with ThreadPoolExecutor(max_workers=4) as ex:
        hashes={t['name']:sha for t,sha in zip(a['artifacts'],ex.map(lambda f:verify(c,D,f),a['artifacts']))}
    assert hashes=={f['path']:file_sha(D/f['path']) for f in read(D/'archive-files.json')['files']};save(D/'readback.json',hashes)
    p=read(D/'protocol.json');rec=next(x for x in c.request('/runs?'+urlencode(dict(method=p['analysis']['method_version'])))['items'] if x['id']==rid);du=next(x for x in c.preflight(p)['matches'] if x['run_id']==rid)
    save(D/'closeout.json',dict(run=rid,artifacts=len(hashes),review=a['evidence_status'],missing=a['missing_core_roles'],receipt=a['receipt_sha256'],dedup=du,increment=rec['reason']))
def finish(w,model):
    d=D/'model' if model else D
    assert all(file_sha(w/k)==v for k,v in read(d/'readback.json').items())
    report='旗面列色与按位置取色.md' if model else '原图与条带顺序.md'
    text=(w/report).read_text('utf8')
    from re import sub
    def memo_link(match):
        url=match.group(1)
        if '://' in url:return match.group()
        target=(w/url).resolve(strict=True)
        return '](../../../'+target.relative_to(root).as_posix()+')'
    text=sub(r'\]\(([^)]+)\)',memo_link,text)
    memo(3164 if model else 3163,'同一面旗的完整色序、反向列色及单个条带的原生生成' if model else '从出版文字和逐像素扫描验证真实旗面条带序列',text,read(d/'closeout.json'))
    for n in ('tmp','browser-tmp'):
        f=w/n
        if f.is_dir() and f.resolve().parent==w.resolve() and not any(f.iterdir()):f.rmdir()
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare':prepare()
    elif mode=='send':send(sys.argv[2])
    elif mode=='finish':finish(D,False)
    else:
        w=Path(sys.argv[2]).resolve(strict=True)
        if mode=='model-send':
            assert not read(w/'band-browser.json')['errors']
            archive(w,D/'model',{'物品条带-3D.html':'derived','band-browser.json':'reproducibility','band-validation.json':'reproducibility','band-lookup.json':'derived','旗面列色与按位置取色.md':'derived','band-audit.json':'evidence'},['flag_band_review.py','flag_band_replay.html','test_flag_band.cjs','flag_band_model_audit.py'])
        elif mode=='model-finish':finish(w,True)
