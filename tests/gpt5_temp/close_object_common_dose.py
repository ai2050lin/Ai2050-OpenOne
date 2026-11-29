"""Read back the common-dose assay and validate resolution of the formerly unmatched pairs."""
import hashlib, json, re, shutil, sys
from pathlib import Path
from urllib.request import Request
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha
def read(f):return json.loads(f.read_bytes())
def rows(f):return [json.loads(v) for v in f.read_bytes().splitlines()]
def close(w,token):
    base=ROOT/'tests/gpt5/result/real_object_color_shared_units_v1'
    out=checked_dir(base/'common-dose',32*2**20,operation='等幅部分抑制结果验收')
    rep=read(w/'conclusion.json');rr=rows(w/'case_results.jsonl');qs=rows(w/'questions.jsonl')
    qa=read(out/'browser-check.json');assert len(rr)==len(qs)==qa['cases']==78 and not qa['errors'] and qa['locked']
    parent=read(base/'closeout.json');src=Path(parent['work'])
    d=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',(w/'overlap-3d.html').read_text(encoding='utf8'),re.S)[1]);v={r['id']:r for r in d['rows']};units=d['units']
    dmin=[];dmax=[]
    with np.load(w/'historical-native.npz') as z,np.load(src/'historical-native.npz') as parent_z:
        assert np.array_equal(z['ids'],parent_z['ids']) and np.array_equal(z['a'],parent_z['a'])
        for j,(r,q) in enumerate(zip(rr,qs,strict=True)):
            i=r['case_id'];vv=v[i];assert q['case_id']==str(z['ids'][j])==i and vv['prompt']==q['prompt']==r['input'] and vv['token']==q['input_ids'][-1]
            a=(z['a'][j,units].astype(np.uint32)<<16).view(np.float32);assert vv['values']=={'a':a.tolist()}
            assert r['output']==r['arms']['native']['top_text']==vv['answer'] and all(vv['arms'][k]==[arm[u] for u in ('T','D','TV','top_text')] for k,arm in r['arms'].items())
            for k,y in zip(z['gamma_keys'],z['gamma'][j]):assert 0<=r['coefficients'][str(k)]==y<=1
            ratio=[]
            for k,y in zip(z['dose_keys'],z['dose'][j]):
                assert r['actual_doses'][str(k)]==y;ratio.append(y/r['budget'])
            assert r['matched']==bool(r['restored'] and r['budget']>=1 and min(ratio)>=.95 and max(ratio)<=1.05)
            dmin.append(min(ratio));dmax.append(max(ratio))
    for t in qa['tests']:assert t['a']['raw']==v[t['id']]['values']['a'][units.index(5556)]
    ric=rep['contrasts'];ok=lambda k:all(ric[f'{c}/{f}/{k}']['passed'] for c in ('green','gray') for f in (0,1))
    terms={'S-T-rotation':'共享组 · 色词胜算 · 旋转对照','S-T-control':'共享组 · 色词胜算 · 等数对照','Own-D-rotation':'本色独有组 · 色别分差 · 旋转对照','Own-D-control':'本色独有组 · 色别分差 · 等数对照','Own-D-opposite':'本色独有组 · 色别分差 · 另一色独有组','S-stronger-T':'共享组是否更强地提高色词整体胜算','Own-stronger-D':'本色独有组是否更强地提高色别分差'}
    doc=['# 把不同神经元组压低到同一可达幅度后，绿灰怎样竞争？','',
         '使用上轮完全相同的 39 个照片物类，每个物类两道命名题，沿用所有原值和逐题选定的对照单元。先前两组完全关闭时产生的原生写入变化相差约二至三倍，四组比较均无合格例。新协议在看到该失配后独立冻结，针对同一批已曝光物类做复核。','',
         '把共享、绿色独有、灰色独有和对应的三组等数对照分别完全关闭，读取上轮实测的六个原生残差变化范数。每题取最小值的 65% 当共同剂量。在本地 Qwen3-14B 的同一计算形状下，用十次二分在原生激活和零之间调节各组，误差只用范数衡量。各组的实际变化、旋转对照均须落在目标的 95% 至 105% 之间。每题保留 T（基本色词整体对其余词的 log 胜算）、D（参照色对另一个色的 log 分差）、全词表总变差和首词。','',
         f"78 题中 {rep['matched']} 题满足全部剂量条件，{rep['restored']} 题原生恢复。所有实际/目标范数比范围 {min(dmin):.4f}–{max(dmax):.4f}。新矿种留出仍按父实验的行为门另计。",'',
         '| 比较 | 绿，问法一／二 | 灰，问法一／二 | 四格均过门 |','|---|---:|---:|---|']
    for k,title in terms.items():
        fmt=lambda c:' / '.join('无' if ric[f'{c}/{f}/{k}']['mean'] is None else f"{ric[f'{c}/{f}/{k}']['mean']:.3f}" for f in (0,1))
        doc.append(f"| {title} | {fmt('green')} | {fmt('gray')} | "+('是' if ok(k) else '否')+' |')
    doc+=['','均值以 logit 为单位，正值支持该行预测。四格均过门要求两种颜色各两种问法的 99% 物类重采样区间下限大于零、超过半数物体方向相符，且符合预设最小样本及覆盖。完整结果逐格报告区间、题数及正号比例。','',
          ('共享组相对两类对照提高这批物类的色词整体胜算。' if ok('S-T-control') and ok('S-T-rotation') else '共享组的色词整体效应未通过全部要求。')+
          ('在相同剂量下，本色独有组相对异色独有组及两类对照，在两个颜色的两种问法上都提高相应色别分差。' if all(ok(k) for k in ('Own-D-control','Own-D-rotation','Own-D-opposite')) else '本色独有组的色别优势未通过全部对照和问法。')+
          ('两项组间职责比较同时过门。' if ok('S-stronger-T') and ok('Own-stronger-D') else '对共享和独有组的两项职责比较未同时过门，不能将两组分别命名为专职作答组和专职色别组。'),'']
    for c in ('green','gray'):
        group=[r for r in rr if r['expected']==c and r['matched']]
        if not group:continue
        r=min(group,key=lambda r:r['contrasts']['Own-stronger-D'])
        doc.append(f"- {r['case_id']} 原本首词为 {r['output']!r}。本色独有组相对异色独有组的色别差为 {r['contrasts']['Own-D-opposite']:.3f}；本色独有组与共享组相对于各自等数对照的色别效应之差为 {r['contrasts']['Own-stronger-D']:.3f}。符号分别按上述两个假设定义。")
    doc+=['',f"三维回放核对 {len(rr)*len(units):,} 个 A 原值、全部原题和逐臂显示指标。原归档只保存这些题的末位置 A 及残差，G/U 缺测。已修复的剂量条件、重复问法、原生恢复次数不增加独立物类。研究证据待独立审核。"]
    f=out/'相同原生剂量-职责复核.md';f.write_text('\n'.join(doc)+'\n',encoding='utf8')
    c=Client(token_file=token);rid=rep['run_id'];proof=read(w/'server-receipt.json')
    extra={'common-dose-report.md':f,'common-dose-browser.json':out/'browser-check.json','common-dose-qa.cjs':ROOT/'tests/gpt5/test_real_object_overlap_view.cjs'}
    ack=c.request('/runs/'+rid+'/receipt?verify=true')
    if not set(extra)<={a['name'] for a in ack['artifacts']}:
        manifest=read(w/'archive-files.json')
        for n,srcfile in extra.items():
            shutil.copyfile(srcfile,w/n);manifest['files'].append(dict(path=n,role='script' if n.endswith('.cjs') else 'derived',retention='important'))
        save(w/'common-dose-files.json',manifest);ack=c.submit(rid,w/'common-dose-files.json','completed',json.dumps(rep,ensure_ascii=False),parent_manifest_sha=proof['manifest_sha256'])
    verified=c.request('/runs/'+rid+'/receipt?verify=true');assert verified['readback_verified'] and ack['receipt_sha256']==verified['receipt_sha256']
    for a in verified['artifacts']:
        with c.http.open(Request(c.base+'/api/test-archive/objects/'+a['sha256'],headers=c.auth),timeout=160) as res:assert hashlib.file_digest(res,'sha256').hexdigest()==a['sha256']==file_sha(w/a['name'])
    save(out/'closeout.json',dict(run=rid,receipt=verified['receipt_sha256'],artifacts=len(verified['artifacts']),evidence=verified['evidence_status'],values=len(rr)*len(units),work=str(w.resolve()),effects={k:ok(k) for k in terms},range=[min(dmin),max(dmax)]))
    print(rid,verified['receipt_sha256'],len(verified['artifacts']))
if __name__=='__main__':close(Path(sys.argv[1]),Path(sys.argv[2]))
