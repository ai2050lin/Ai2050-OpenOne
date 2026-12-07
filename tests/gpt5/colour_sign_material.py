"""Bind reference backgrounds and outlines to individual public FHWA sign designs."""
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
from urllib.request import Request,urlopen

from colour_source_fallible_card import HERE,previous
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,
    digest,file_sha,read,readback,save,validate_plan)
from white_source_shape_field_preflight import lines


OUT=HERE/'result/colour_sign_material_v1'
SCRIPT=Path(__file__).resolve()
RUN='fhwa-sign-reference-background-outline-v1'
METHOD='qwen14-colour-sign-material.v1'
BASE='https://mutcd.fhwa.dot.gov/htm/2009r1r2r3/part2/'
FIGURES={
    '2b_01':{'R1-1':'stop','R1-2':'yield','R1-3P':'all way','R1-2aP':'to oncoming traffic','R1-10P':'except right turn'},
    '2b_03':{'R2-1':'speed limit','R2-2P':'truck speed limit','R2-3P':'night speed limit','R2-4P':'minimum speed',
             'R2-6P':'increased fines','R10-18':'traffic laws photo enforced','R10-19P':'photo enforcement symbol'},
    '2b_10':{'R4-1':'do not pass','R4-2':'pass with care','R4-3':'slower traffic keep right','R4-7':'keep right of traffic island',
             'R4-9':'stay in lane','R4-10':'runaway vehicles only','R4-13':'slow vehicle turnout ahead','R4-17':'do not drive on shoulder'},
    '2c_08':{'W4-1':'merging traffic','W4-3':'added lane','W4-5P':'no merge area','W6-3':'two-way traffic',
             'W9-1':'right lane ends','W9-7':'right lane exit only ahead','W14-3':'no passing zone'}}
RULE='Frozen code roster; match exact code plus explicitly described sign outline and board/background colour. Yellow group inheritance allowed only for Figure 2C-8 with its explicit all-sign statement. Ignore border, text and symbol colour. Keep figure, edition and code. Distinct codes in one design series are not independent object families.'


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts=[]

    def handle_data(self,data):
        self.parts.append(data)


def analyse(text,fig,code):
    m=re.search(r'\b'+re.escape(code)+r' is shown as (.*?)(?:\.|$)',text)
    if not m:
        return None
    sentence=m[1].lower()
    outlines=('downward-pointing equilateral triangle','pennant-shaped isosceles triangle','vertical rectangular',
              'horizontal rectangular','diamond-shaped','octagonal','square')
    outline=next((s for s in outlines if s in sentence),None)
    bg=re.search(r'(?:on a (white|black|red|yellow) background)|(?:(white|black|red|yellow) (?:sign|plaque))',sentence)
    color=next((x for x in bg.groups() if x),None) if bg else None
    rule='code description'
    if not color and fig=='2c_08' and 'they are yellow with black borders and legends' in text.lower():
        color,rule='yellow','explicit entire figure background'
    return dict(background=color,outline=outline,color_rule=rule) if color and outline else None


def main():
    checked_dir(OUT,80*2**20,operation='FHWA 冻结版样式材料')
    client,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    roster=[dict(case_id=c,principal_series=c.split('-')[0],figure=f,name=n,
                 reference=BASE+'fig'+f+'_longdesc.htm',referent='US 2009 MUTCD revisions 1–3 design '+c)
            for f,entries in FIGURES.items() for c,n in entries.items()]
    if not (OUT/'registration.json').is_file():
        if client.request('/runs?method='+METHOD+'&limit=1')['total']:
            raise ValueError('Material already registered')
        previous.write_jsonl(OUT/'questions.jsonl',roster)
        sha=file_sha(OUT/'questions.jsonl')
        code=file_sha(SCRIPT)
        plan=read(previous.SOURCE_FIELDS/'protocol.json')
        plan.update(title='FHWA 同一标志设计的底色和外轮廓参考材料',objective='为颜色与形状提供按设计编号可核对的外部标签',
                    principle=RULE,hypothesis='Official figure descriptions identify both background and outline of a fixed referent.',
                    alternatives='Mixing legend or border colour, series redundancy, or a design different from a physical specimen.',
                    criteria=RULE,entrypoint_sha256=code,execution_args=[])
        plan['dataset']=dict(id='fhwa-mutcd-sign-face-and-shape',revision='2009-r1-r2-r3',case_count=len(roster),
                          content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest(roster),exposure='Open material only, not model tested.')
        plan['acquisition']=dict(model_id='FHWA reference material only',model_snapshot=digest('No model used'),
            tokenizer_sha256=digest('No tokenizer used'),inputs_sha256=sha,code_sha256=code,environment_sha256=digest('python-stdlib-html'),
            precision='published text; categorical fields',seed=0,generation={'model_calls':0},
            capture=dict(layers=['official reference'],readouts=['background','board outline'],boundary='Figure-level scope fixed in 2009 revision 1–3.'))
        plan['analysis']=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest([RULE,roster]),selection=dict(rule=RULE),
                          required_artifact_roles=['questions','results','case_results','protocol','log','script','reproducibility'])
        validate_plan(plan)
        check=client.preflight(plan)
        save(OUT/'preflight.json',check)
        save(OUT/'protocol.json',plan)
        shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
        reg=client.start(check,RUN,'new_acquisition','首次成对取得同一官方标志设计的板面底色与外形，纯材料。','')
        if reg['plan_sha']!=digest(plan):
            raise ValueError('Material registration mismatch')
        save(OUT/'registration.json',reg)
    cache={}
    for fig in FIGURES:
        url=BASE+'fig'+fig+'_longdesc.htm'
        f=OUT/(fig+'.html')
        if not f.exists():
            with urlopen(Request(url,headers={'User-Agent':'AI2050 reference material research'}),timeout=30) as response:
                if response.geturl().lower()!=url.lower():
                    raise ValueError('Unpinned source redirect')
                raw=response.read(1_000_000)
                if len(raw)>=1_000_000:
                    raise ValueError('Unexpectedly large source')
            f.write_bytes(raw)
        extractor=Text()
        extractor.feed(f.read_bytes().decode('utf-8',errors='replace'))
        cache[fig]=' '.join(' '.join(extractor.parts).split())
    items=[]
    for q in roster:
        fig=q['figure']
        labels=analyse(cache[fig],fig,q['case_id'])
        items.append(q|dict(labels=labels,reference_sha256=file_sha(OUT/(fig+'.html'))))
    good=[q for q in items if q['labels']]
    save(OUT/'case_results.json',items)
    save(OUT/'conclusion.json',dict(codes=len(items),both_labels=len(good),published_figures=len(cache),domain_count=1,
        design_series=dict(Counter(x['principal_series'] for x in good)),colors=dict(Counter(x['labels']['background'] for x in good)),
        shapes=dict(Counter(x['labels']['outline'] for x in good)),missing=[x['case_id'] for x in items if not x['labels']],
        independently_competitive_model_families=0,interpretation='Public design labels. Field specimens, competition, lexical exposure and generalization to other physical domains not tested.'))
    (OUT/'runtime.log').write_text(f'Inspected {len(cache)} designated figures, {len(good)}/{len(items)} paired labels. No model run.\n',encoding='utf-8')
    roles={'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results','protocol.json':'protocol',
           'runtime.log':'log',SCRIPT.name:'script','preflight.json':'reproducibility','centre-search.json':'reproducibility',
           'registration.json':'reproducibility',**{f+'.html':'reproducibility' for f in cache}}
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=r,retention='core') for k,r in roles.items()]))
    path=OUT/'server-receipt.json'
    receipt=read(path) if path.is_file() else client.submit(RUN,manifest,'completed','编号级样式外部标签与覆盖限制。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Verified',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
