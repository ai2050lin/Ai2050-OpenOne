"""Visualize original transverse sample pixels and aligned native, per-step MLP units."""
import base64
import json
from pathlib import Path
import sys
import numpy as np
from flag_band_sources import D,ROOT,OUT,read,rows,save,file_sha
from PIL import Image
from io import BytesIO
from zipfile import ZipFile

def build(w=None):
    rlist=rows(D/'case_results.jsonl');answers={};qs={};location={};tokens={};field_dirs=[];old_ids=set()
    if w:
        from flag_band_qwen import F
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(F.B.MODEL,local_files_only=True)
        qs={q['case_id']:q for q in rows(w/'questions.jsonl')};answers={x['case_id']:x for x in rows(w/'case_results.jsonl')}
        assert qs.keys()==answers.keys()
        config=read(w/'protocol.json')['analysis']['selection'];units=config['units']
        field_dirs=[w]
        if 'baseline' in config and all('original_id' in q for q in qs.values()):
            if config.get('baseline_folder'):
                old=(ROOT/config['baseline_folder']).resolve(strict=True)
                assert old.is_relative_to(ROOT) and read(old/'conclusion.json')['run']==config['parent']
                receipt=read(old/'server-receipt.json')
                assert receipt['run_id']==config['parent'] and receipt['readback_verified']
                hashes={a['name']:a['sha256'] for a in receipt['artifacts']}
            else:
                prior=read(D/'model/closeout.json');assert prior['run']==config['parent']
                old=ROOT/prior['work'];hashes=read(D/'model/readback.json')
            assert hashes['case_results.jsonl']==config['baseline'] and read(old/'protocol.json')['analysis']['selection']['units']==units
            for f in ('case_results.jsonl','questions.jsonl',*(p.name for p in old.glob('*.npz'))):
                assert file_sha(old/f)==hashes[f]
            old_ids={q['original_id'] for q in qs.values()}
            field_dirs.append(old)
            for q in rows(old/'questions.jsonl'):
                if q['case_id'] in old_ids:qs[q['case_id']]=q
            for a in rows(old/'case_results.jsonl'):
                if a['case_id'] in old_ids:answers[a['case_id']]=a
            assert qs.keys()==answers.keys() and old_ids.issubset(answers)
        for folder in field_dirs:
            for f in sorted(folder.glob('*-steps.npz')):
                with np.load(f,allow_pickle=False) as z:
                    raw=(z['values'].astype(np.uint32)<<16).view(np.float32)
                    for i,(cid,step) in enumerate(zip(z['ids'].tolist(),z['step'].tolist())):
                        if folder!=w and cid not in old_ids:continue
                        assert cid in answers and (cid,step) not in location
                        location[cid,step]=raw[i].tolist()
        token_ids={t for a in answers.values() for t in a.get('generated_ids',[])}|{q['input_ids'][-1] for q in qs.values()}
        tokens={t:tokenizer.decode([t],skip_special_tokens=False,clean_up_tokenization_spaces=False) for t in token_ids}
    else:units=[]
    output=[];index=[]
    with ZipFile(OUT/'flagpedia-640.zip') as z:
        for r in rlist:
            m=r.get('measurement',{});ref=r.get('reference',{})
            item=dict(code=r['case_id'],name=r['name'],missing=r['missing'],order=ref.get('seq'),axis=ref.get('axis'),notes=r.get('description',''),group=r.get('family'),decoration=r.get('decoration'),bands=m.get('points',[]),questions=[])
            if 'image' in r:
                im=np.asarray(Image.open(BytesIO(z.read(r['image']))).convert('RGBA'));assert all(im[y,x].tolist()==rgba for band in item['bands'] for x,y,*rgba in band)
            for cid,q in qs.items():
                if q['code']!=item['code']:continue
                a=answers[cid];steps=[]
                for j,t in enumerate(a.get('generated_ids',[])):
                    steps.append(dict(token=t,read_pos=len(q['input_ids'])+j-1,input_token=q['input_ids'][-1] if not j else a['generated_ids'][j-1],values=location.pop((cid,j))))
                display=dict(id=cid,prompt=q['prompt'],expected=q['expected'],output=a.get('output'),missing=a.get('missing'),first_file=a.get('full_field'),steps=steps)
                if 'physical_expected' in q:
                    display.update(physical=q['physical_expected'],source=q['source'],donor=q['donor'] if q['source']=='swapped' else None,original=q['original_id'] if cid not in old_ids else None)
                    if 'vocabulary' in q:
                        display['condition']=('旗名' if q['context']=='flag' else '中性表头')+' · '+('色词' if q['vocabulary']=='colour' else '普通词')+' · '+('原序刊印' if q['order']=='listed' else '倒序刊印')
                if cid in old_ids:display['prior_folder']=field_dirs[1].name
                item['questions'].append(display)
            output.append(item);index.append(dict(code=item['code'],name=item['name'],order=item['order'],remarks=item['missing'],ids=[q['id'] for q in item['questions']]))
    assert not location
    dst=w or D;lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    temp=Path(__file__).with_name('flag_band_replay.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('/*FFLATE*/',(ROOT/'frontend/node_modules/fflate/umd/index.js').read_text('utf8'))
    licenses=lib.with_suffix('.js.LICENSE.txt').read_text('utf8')+(ROOT/'frontend/node_modules/fflate/LICENSE').read_text('utf8')
    filename='物品条带-3D.html';default=next(r for r in output if r['order'] and not r['missing'] and (not w or any(q['steps'] for q in r['questions'])))
    full={};limits={k:.00001 for k in 'gua'}
    if w:
        for folder in field_dirs:
            for path in folder.glob('*-B39.npz'):
                assert path.name not in full
                full[path.name]=file_sha(path)
                with np.load(path,allow_pickle=False) as z:
                    for k in 'gua':limits[k]=max(limits[k],float(abs((z[k].astype(np.uint32)<<16).view(np.float32)).max()))
    payload=dict(items=output,units=units,first=default['code'],hashes=full,full_limits=limits,tokens=tokens)
    (dst/filename).write_text(temp.replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))+'<template>'+licenses.replace('<','&lt;')+'</template>',encoding='utf8')
    save(dst/'band-lookup.json',index);ex=default['questions'][0] if w else None
    counts=sum(len(q['steps']) for r in output for q in r['questions'])
    validation=dict(file=filename,example=default['code'],rgba=default['bands'][0][0][2:],n_steps=counts,aligned_units=len(units)*3*counts,first_unit=units[0] if units else None,first_value=ex['steps'][0]['values'][2][0] if ex else None,first_file=ex['first_file'] if ex else None,missing=next(r['code'] for r in output if not r['bands']))
    if old_ids:
        swapped=next(q for q in default['questions'] if q.get('original') and (q.get('source')=='swapped' or q.get('condition')) and q['expected']!=q['physical'])
        orig=next(q for q in default['questions'] if q['id']==swapped['original'])
        validation.update(old_questions=len(old_ids),old_steps=sum(len(a['generated_ids']) for cid,a in answers.items() if cid in old_ids),swapped=swapped['id'],original=orig['id'],old_value=orig['steps'][0]['values'][2][0],expected=swapped['expected'],physical=swapped['physical'])
    save(dst/'band-validation.json',validation)
def lookup(term):
    model=D/'model/closeout.json'
    for p in [D]+([ROOT/read(model)['work']] if model.exists() else []):
        if (p/'band-lookup.json').exists():
            for a in read(p/'band-lookup.json'):
                if term.casefold() in (a['code'],a['name'].casefold()):print(json.dumps(dict(a,replay=str(p/'物品条带-3D.html')+'#'+a['code']),ensure_ascii=False))
if __name__=='__main__':build(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None)
