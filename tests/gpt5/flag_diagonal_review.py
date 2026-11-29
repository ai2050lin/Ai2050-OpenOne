"""Join the same named corner to publications, complete answers and native BF16 fields."""
import base64
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import zlib
import numpy as np
from PIL import Image
from flag_diagonal_reference import D,OUT,ROOT,rows,read,save,corners

def build(w=None):
    field={};qa={};answers={};limits={k:.00001 for k in 'gua'}
    if w:
        qmap={q['case_id']:q for q in rows(D/'model/questions.jsonl')};rr=rows(w/'case_results.jsonl');rep=read(w/'conclusion.json')
        parent=ROOT/read(OUT/'closeout-behavior.json')['work'];assert len(qmap)==len(rr)
        loaded={}
        for r in rr:
            q=qmap[r['case_id']];p=qa.setdefault((q['code'],q['which']),[])
            e=dict(id=q['case_id'],frame=q['frame'],prompt=q['prompt'],entity=q['entity_tokens'],token=q['input_ids'][-1],pos=len(q['input_ids'])-1,
                   answer=r.get('output'),tokens=r.get('generated_ids'),eos=r.get('eos'),missing=r.get('missing'),field=None)
            if 'raw_file' in r:
                f=(parent if r['reused'] else w)/r['raw_file']
                if f not in loaded:
                    with np.load(f,allow_pickle=False) as z:loaded[f]=({s:i for i,s in enumerate(z['ids'].tolist())},{k:z[k] for k in 'gua'})
                ids,arr=loaded[f];j=ids[r['raw_id']];native={};vals={}
                for k in 'gua':
                    a=arr[k][j];assert a.dtype==np.uint16 and a.shape==(17408,)
                    vals[k]=float((a[-1:].astype(np.uint32)<<16).view(np.float32)[0])
                    limits[k]=max(limits[k],float(np.abs((a.astype(np.uint32)<<16).view(np.float32)).max()))
                    native[k]=base64.b64encode(zlib.compress(a.astype('<u2',copy=False).tobytes())).decode()
                e['field']=native;field[(q['code'],q['which'],q['frame'])]=vals
            p.append(e);answers[q['case_id']]=r.get('output')
        assert len(field)==rep['observed'];assert len(answers)==rep['prepared']
    charts=[];index=[];frozen={r['code']:r for r in rows(D/'both-corners.jsonl')}
    with ZipFile(OUT/'flagpedia-640.zip') as rawimgs:
        for r in rows(D/'reference-cases.jsonl'):
            code=r['iso'];old=frozen[code];raw=rawimgs.read(old['image']);im=Image.open(io.BytesIO(raw)).convert('RGBA')
            base=corners(np.asarray(im),np.linspace(.01,.04,7));im.thumbnail((180,120));buf=io.BytesIO();im.save(buf,format='PNG');thumb=base64.b64encode(buf.getvalue()).decode()
            if 'factbook' in r:
                source=corners(np.asarray(Image.open(D/'factbook'/(code+'.gif')).convert('RGBA')),np.linspace(.01,.04,7));assert source==r['factbook'] and base==r['flagpedia']
            else:source={}
            for key,label in [('upper','左上'),('lower','右下')]:
                pixel=base[key];alt=source.get(key);items=sorted(qa.get((code,key),[]),key=lambda e:e['frame'])
                cid=code+'-'+key
                charts.append(dict(code=cid,id=r['name']+' '+label,name=r['name']+' '+label,group=r['parent_group'],pair=None,missing=r['missing'],old=r[key],modern=pixel['colour'],xy=pixel['xy'],rgba=pixel['rgba'],other=alt,thumb=thumb,questions=items))
                index.append(dict(code=code,name=r['name'],part=key,id=cid,expected=r[key],questions=[dict(id=q['id'],output=q['answer'],missing=q['missing']) for q in items]))
    template=(ROOT/'tests/gpt5/flag_corner_replay.html').read_text('utf8')
    template=template.replace('旗角原像素</option>','Flagpedia 原像素</option><option value="factbook">2012 图册原像素</option>')
    template=template.replace("if(f==='pixel'){","if(f==='pixel'||f==='factbook'){\n   if(f==='factbook'){if(!o.other){empty('无 · 此图册缺图');return}o={...o,xy:o.other.xy,rgba:o.other.rgba}}")
    template=template.replace("const sequence=++request,o=","const sequence=++request;let o=").replace("历史与现代参照一致 · ","两份图样在指定部位一致 · ").replace("+'　历史 '+o.old+'　现代 '","+'　参照 '+(o.old||'无')+'　Flagpedia '")
    if not w:template=template.replace('<option value="a">','</select><select hidden><option value="a">',1)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    s=template.replace('/*__PLOTLY__*/',lib.read_text('utf8')).replace('__LICENSE__',lib.with_suffix('.js.LICENSE.txt').read_text('utf8'))
    dst=w or D;fn='双角-模型-3D.html' if w else '双角-参照-3D.html';(dst/fn).write_text(s.replace('__PAYLOAD__',json.dumps(dict(flags=charts,limits=limits),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')),encoding='utf8')
    save(dst/'diagonal-index.json',index)
    ex=next(r for r in charts if r['code'].endswith('lower') and r['other'] and (not w or any(q['field'] for q in r['questions'])))
    unseen=next((r['code'] for r in charts if r['questions'] and r['questions'][0]['missing']),None)
    save(dst/'diagonal-validation.json',dict(file=fn,example=ex['code'],other=ex['other']['rgba'][-1],pixel=ex['rgba'][-1],field=field.get((ex['code'].split('-')[0],'lower',0)),held=unseen,native_values=len(field)*17408*3,polar_coordinates=sum(49*(1+bool(c['other'])) for c in charts),items=len(charts)))
def lookup(name):
    for root in [D,D/'model']:
        if not (root/'diagonal-index.json').is_file():continue
        for r in read(root/'diagonal-index.json'):
            if name.casefold() in (r['code'],r['id'],r['name'].casefold()):
                print(json.dumps(dict(r,replay=read(root/'diagonal-validation.json')['file']+'#'+r['id'],directory=str(root)),ensure_ascii=False))
if __name__=='__main__':build(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None)
