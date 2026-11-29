"""Prepare counterbalanced participant-only forms and query aggregate case-index coverage."""
from pathlib import Path
from urllib.request import Request
from urllib.parse import urlencode
from datetime import datetime
import json
import sys
from unaided_dual_target import OUT,PREVIOUS,TEST,Client,read,save,file_sha

MATERIAL=[
    (['baking soda','sodium bicarbonate'],'The dry, unmixed, food-grade powder.'),
    (['cocoa','medium fat cocoa'],'The dry, unsweetened powder before mixing, with 10% to less than 22% fat by weight.'),
    (['ground cinnamon','ground cinnamon'],'The dry, unmixed ground spice, before cooking.'),
    (['matcha','matcha'],'The dry, unsweetened tea powder, before adding water.')]
FORMS=['powder-form-'+c+'.txt' for c in 'ABCD']

def build():
    p=read(PREVIOUS/'material.json');assert p['variants']['cocoa']==MATERIAL[1][0]
    prior=read(TEST/'alias-pairs.json')
    assert {'cocoa','baking soda','cinnamon','matcha'}<={r['name'] for r in prior['rows']}
    mapping={}
    for j,file in enumerate(FORMS):
        indices=[(j+i)%4 for i in (0,1,3,2)]
        variant=j%2
        rows=[dict(item=i,name=MATERIAL[i][0][variant],scope=MATERIAL[i][1]) for i in indices]
        mapping[file]=rows
        title=f'Appearance of everyday ingredients · Form {"ABCD"[j]}'
        text=[title,'','Complete one form only. Answer from your own experience, without looking anything up.',
              'Do not enter your name. For each item, write its most typical color in your own words.',
              'You may list several equally typical colors, write “varies” or “unsure”, or skip any item.',
              'If you have never encountered the named item or the wording is unclear, say so.','']
        for k,r in enumerate(rows,1):
            text += [f"{k}. {r['name']} · {r['scope']}",'Color or colors: _______________________',
                     'How familiar is this item?  Unfamiliar / Somewhat familiar / Very familiar',
                     'Optional comment about what you pictured: _______________________','']
        (OUT/file).write_text('\n'.join(text),encoding='utf8')
    save(OUT/'form-design.json',dict(forms=mapping,recruited=0,responses=0,distributed=False,
       intended='English-reading volunteers; assign one form per independent respondent, advance A-B-C-D regardless of answers. Keep family and aliases counterbalanced. These are materials, not validated new families.',
       scoring='Keep raw free response, uncertainty, multiple colours and familiarity. Before obtaining responses, register target population, minimum respondent count and blind bilingual coding/consensus rules. Soda and cocoa have two names. Ground cinnamon and matcha are state-specific controls with a repeated label, pending independent aliases. No model answer, reference colour, results or research hypothesis in participant forms.'))

def index(token):
    cl=Client(token_file=token);snapshot=read(TEST/'protocol.json')['acquisition']['model_snapshot']
    queries=list(dict.fromkeys(name for names,_ in MATERIAL for name in names))
    out={}
    for term in queries:
        args=dict(q=term,source='case',snapshot=snapshot,offset=1000000000,limit=1)
        path='/api/research/workspace/private/evidence?'+urlencode(args)
        request=Request(cl.base+path,headers={**cl.auth,'Accept':'application/json'})
        try:
            with cl.http.open(request,timeout=75) as fp:r=json.load(fp)
            assert r['schema']=='workspace_evidence_search.v1' and r['visibility']=='authorized' and r['items']==[]
            out[term]=dict(total=r['total'],omissions=r['omissions'],scope_totals=r['scope_totals'])
        except Exception as exc:
            out[term]=dict(total=None,reason=type(exc).__name__,http_status=getattr(exc,'code',None))
        save(OUT/'material-index.json',dict(snapshot=snapshot,source='case',terms=out,queried=datetime.now().isoformat(timespec='minutes'),
             scope='Only aggregate current private case-index keyword counts. High offset excludes actual question text. Scope limits and search terms cannot certify no prior identity or sealed-family overlap.'))
        print(term,out[term].get('total'),out[term].get('http_status'),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='forms':build()
    elif sys.argv[1]=='index':index(sys.argv[2])
