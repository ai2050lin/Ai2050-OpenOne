"""Technical readback only. Check archived axes and redraw existing P4560 estimates."""
from pathlib import Path
import hashlib
import csv
import json
import sys
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from deploy.storage_policy import check_write

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'tests/gpt5'
P = SRC / 'result'
GLM = ROOT / 'tests/glm5'
OUT = P / 'p4568'
refs = {}


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def checked(path, expected):
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    need(actual == expected, path)
    refs[path.relative_to(ROOT).as_posix()] = actual
    return path


def read(path):
    return json.loads(path.read_text('utf-8'))


def stage(base, doc, label, fname):
    folder = base / label
    idx = read(checked(folder / 'local/index.json', doc['success'][label]))
    need(idx['state'] == 'completed', label)
    plan = read(checked(folder / 'offline_plan.json', idx['plan']))
    return checked(folder / 'local' / fname, idx['files'][fname]), plan


def inspect():
    base = P / 'p4560'
    doc = read(checked(base / 'final.json','a59cfe05bd99d42e4b9bcc9f4790aa02a1767335918d08797b624c8975015e62'))
    for file in ['p4560_base.py','p4560_early.py','p4560_retrieve.py']:
        checked(SRC / file, doc['code'][file])
    field, plan = stage(base,doc,'early','pool20.npy')
    arms = plan['design']['arms']
    need(arms == 'F E name03 name47 prefix03 prefix47'.split(), 'unexpected arm axis')
    need('F natural, E cut B0..7' in plan['design']['scope'],'intervention definition')
    prev = P / 'p4559'
    old = read(checked(prev / 'final.json',doc['parent']))
    roster = read(stage(prev,old,'roster','bank.json')[0])
    with np.load(stage(prev,old,'readout','pairs.npz')[0]) as pairs:
        idx = pairs['idx']
    need(idx.shape == (334,2,2) and np.unique(idx).size == 1336, 'rows')
    subjects = [a for a in roster['subjects'] if a['source'] >= 0]
    for owner, form, frame in np.ndindex(idx.shape):
        r = roster['rows'][idx[owner,form,frame]]
        need((owner,form,frame) == (r['owner'],r['form'],r['frame']), 'row mismatch')
    pool = np.load(field)
    need(pool.shape == (1336,6,5120),'field shape')
    checked(GLM/'p4567_mmap_v2.py','c1cc5b5bc036f08235fa80c04cd2ee9ac6208a7724e19a9f3b5e4533990b6c74')
    ref = read(checked(GLM/'result/p4567_mmap_v2/summary.json','c5ff4d99299f20ab7aef768e0046444a15eac228f36f2d510cf1e0e989dea86e'))
    # Reproduce exactly the reported value. No new contrasts.
    a = pool[:,4].astype(float) - pool[:,1]
    b = pool[:,5].astype(float) - pool[:,1]
    x, y = [np.linalg.norm(v,axis=1) for v in (a,b)]
    valid = (x > 0) & (y > 0)
    sim = np.sum(a[valid]/x[valid,None] * (b[valid]/y[valid,None]),axis=1).mean()
    need(abs(sim - ref['prefix_delta_cos']) < 1.e-12,'prefix_delta_cos')
    t = stage(base,doc,'retrieve','summary.csv')[0]
    with t.open(encoding='utf-8-sig') as f:
        table = {r['layer']:r for r in csv.DictReader(f) if
                 (r['sample'],r['method'],r['space']) == ('strict','other','near')}
    need(len(table)==9 and all(r['n']=='42' and r['families']=='10' and r['genera']=='13'
                               for r in table.values()),'retrieval table')
    examples = {s['code']:dict(names=s['names'][:2],rows=list(range(4*j,4*j+4)))
                for j,s in enumerate(subjects) if s['code'] in ('JAMU2','JAOF')}
    return dict(phase=4568, sources=refs, rows='4*owner + 2*form + frame',arms=arms,
                axis_examples_only=examples, reported_cos=float(sim),
                meaning='same row, compare prefix03 - E to prefix47 - E',retrieval=table)


def chart(data):
    out = Image.new('RGB',(1500,780),'#ffffff')
    d = ImageDraw.Draw(out)
    dark, muted, grid, green, rust = '#122C43','#486178','#DCE6EB','#007E78','#AE4A23'
    def txt(x,y,text,size=25,color=dark,strong=False,anchor='lm'):
        font = ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if strong else '')+'.ttc',size)
        d.text((x,y),text,font=font,fill=color,anchor=anchor)
    txt(50,55,'换名字、换提问焦点，还能找到同一种植物吗？',40,strong=True)
    txt(50,116,'P4560  ·  Qwen3-14B  /  同属同色候选  /  严格组 42 种、13 属、10 科  /  按属等权',25,muted)
    table=data['retrieval']
    def xx(v):return 238+float(v)*1450
    for j in range(8):
        x=xx(j*.1)
        d.line((x,212,x,637),grid,2)
        txt(x,190,str(j*10)+'%',21,muted,anchor='mm')
    x=xx(table['B0']['chance'])
    for y in range(212,636,13):d.line((x,y,x,y+6),muted,2)
    for j,l in enumerate([0,8,12,16,20]):
        y=249+j*85
        txt(50,y,'嵌入层' if not l else 'hs['+str(l)+']',26,strong=True)
        for offset,key,c in ([(0,'B0',dark)] if not l else [(-17,'F'+str(l),green),(17,'E'+str(l),rust)]):
            r=table[key]
            y0=y+offset
            a,b,z=[xx(r[k])for k in ['hitLo','hitHi','hit']]
            d.line((a,y0,b,y0),c,4)
            if c==rust:d.rectangle((z-8,y0-8,z+8,y0+8),c)
            else:d.ellipse((z-9,y0-9,z+9,y0+9),c)
            txt(1395,y0,format(float(r['hit']),'.1%'),25,c,True,'rm')
    d.line((48,653,1452,653),grid,2)
    txt(50,693,'●  正常前向',24,green,True)
    txt(295,693,'■  B0–7 切断物名内回看',24,rust,True)
    txt(741,693,'虚线为随机基线 17.1%     横线为命中率的 95% 区间',23,muted)
    txt(50,747,'使用其他科的均值居中后做外部检索。是否高于随机须看配对差区间。该任务不直接测量颜色回答。',23,muted)
    buf=io.BytesIO()
    out.save(buf,format='PNG')
    return buf.getvalue()


if __name__=='__main__':
    mode=sys.argv[-1]
    need(mode in ('local','verify'),'mode')
    check_write(P,4*2**20)
    data=inspect()
    data['script']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(data['axis_examples_only'],data['reported_cos'])
    picture=chart(data)
    data['chart_sha256']=hashlib.sha256(picture).hexdigest()
    if mode=='local':
        OUT.mkdir()
        (OUT/'retrieval.png').write_bytes(picture)
        (OUT/'audit.json').write_text(json.dumps(data,indent=2,sort_keys=True),encoding='utf-8')
    else:
        need(read(OUT/'audit.json')==data and (OUT/'retrieval.png').read_bytes()==picture,'readback')
    print(mode,hashlib.sha256((OUT/'audit.json').read_bytes()).hexdigest())
