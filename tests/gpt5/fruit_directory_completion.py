"""Finish the previous family-index queue and remaining Rosaceae pages with the original criteria."""
from pathlib import Path
from html import unescape
import hashlib
import json
import re
import shutil
from urllib.parse import urlencode
from zipfile import ZipFile
import fruit_index_strata as parent
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,
                                         read,readback,save,validate_plan)

OUT=parent.OUT.parent/'fruit_index_completion_v1'
RUN='fruit-directory-completion-v1'
METHOD='fruit-directory-completion.v1'
RULE='Use the complete archived 42-page index, all 820 previous facts and their exposure ledger. Finish unvisited Rosaceae pages starting at page 7 until the first verified end or page 16, preserving listing identities and alias ambiguity across both snapshots. Collect all previously unqueried eligible details including the old 48-item queue, upper bound 240, with the original no-output ranking, scientific identity, lexical checks and maximum disjoint matching. Technical requirement: all old pending names must be present in the new queue; report any unexamined tail. Twelve disjoint exact pairs required. This is public botanical material acquisition only.'


def verify(cli,folder,rid,needed):
    rec=cli.request('/runs/'+rid+'/receipt?verify=true')
    assert rec['readback_verified'] and rec['receipt_sha256']==read(folder/'readback.json')['receipt_sha256']
    files={r['name']:r['sha256'] for r in rec['artifacts']}
    for n in needed:assert files[n]==file_sha(folder/n)
    return rec['receipt_sha256']


def extend():
    if (OUT/'directory.json').exists():return
    index=read(parent.OUT/'directory.json')
    capped=[p for p in index['pages'] if p['page']==parent.PAGE_LIMIT and p['next_page']]
    assert [(p['query'],p['page']) for p in capped]==[('Rosaceae',6)]
    for page in range(7,17):
        response=parent.bot.source.request('https://plants.ces.ncsu.edu/find_a_plant/',dict(q='Rosaceae',page=page))
        response.raise_for_status()
        html=response.content.decode('utf8');cards=re.findall(r'<article class="plant plant-card">(.*?)</article>',html,re.S)
        if not cards:raise ValueError('Missing index cards')
        details=[]
        for card in cards:
            m=re.search(r'<a class="plant-card_link"[^>]*>\s*<h2>\s*<em>([^<]*)</em>',card)
            if not m or not re.fullmatch(r'[A-Z][a-z]+ [a-z]+(?:-[a-z]+)?',m[1]):continue
            taxon=m[1];details.append(taxon)
            row=index['cards'].setdefault(taxon,dict(queries=[],aliases=[]))
            names=[unescape(s) for s in re.findall(r'<a href="/plants/[^"]+/common-name/[^"]+">([^<]+)</a>',card)]
            row['queries']=sorted(set(row['queries'])|{'Rosaceae'});row['aliases']=sorted(set(names)|set(row['aliases']))
        next_page=bool(re.search(r'href="[^"]*page='+str(page+1)+r'(?:&[^"]*)?"[^>]*>\s*<i class="fa fa-chevron-right',html))
        if details and any(p['detail_names']==details for p in index['pages'] if p['query']=='Rosaceae'):
            raise ValueError('Repeated page')
        index['pages'].append(dict(query='Rosaceae',page=page,url=response.url,detail_names=details,next_page=next_page,
                                   page_sha256=hashlib.sha256(response.content).hexdigest()))
        if not next_page:break
    save(OUT/'directory.json',index)


def main():
    checked_dir(OUT/'source',96*2**20,operation='补完植物科目录未查收尾')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    manifests=[verify(cli,parent.OUT,parent.RUN,['directory.json','new-source-facts.zip','queue.json','conclusion.json','protocol.json','questions.jsonl']),
               verify(cli,parent.prev.OUT,parent.prev.RUN,['public-source-facts.zip']),
               verify(cli,parent.gaps.OUT,parent.gaps.RUN,['case_results.jsonl'])]
    location=read(parent.prev.previous.OUT/'run-location.json')
    manifests.append(verify(cli,parent.prev.previous.OUT,location['run_id'],['material.json']))
    deps=[Path(__file__),Path(parent.__file__),Path(parent.bot.source.__file__)]
    rule=dict(rule=RULE,parents=manifests,source_hashes={f.name:file_sha(f) for f in deps})
    if not (OUT/'registration.json').exists():
        searches={}
        for k,v in [('method',METHOD),('q','植物目录'),('q','果色')]:
            s=cli.request('/runs?'+urlencode({k:v,'limit':100}));searches[v]=dict(total=s['total'],ids=[r['id'] for r in s['items']])
        if searches[METHOD]['total']:raise ValueError('Already registered')
        save(OUT/'centre-search.json',searches)
        p=read(parent.OUT/'protocol.json')
        p.update(title='补完蔷薇科续页和遗留的新属异色材料队列',objective=RULE,principle='Resume original source-only screen and measure the additional independent genus matches.',
            hypothesis='Completing the bounded directory may yield additional disjoint genera or document exhaustion.',
            criteria='Require 12 disjoint exact genus pairs to enter behavior testing; retain previous exclusions.',
            analysis=dict(method_version=METHOD,selection=rule,code_sha256=digest(rule['source_hashes']),scoring_sha256=digest(rule),required_artifact_roles=['questions','case_results','protocol','script','log','results','reproducibility']))
        validate_plan(p);chk=cli.preflight(p)
        assert any(r['run_id']==parent.RUN and 'same_acquisition_key' in r['reasons'] for r in chk['matches'])
        save(OUT/'protocol.json',p);save(OUT/'preflight.json',chk)
        save(OUT/'registration.json',cli.start(chk,RUN,'analysis_only','沿用原材料门，完成未查的目录尾部，排除重复物种。',parent.RUN))
    assert read(OUT/'protocol.json')['analysis']['selection']==rule
    extend()
    old=[]
    for zpath in (parent.prev.OUT/'public-source-facts.zip',parent.OUT/'new-source-facts.zip'):
        with ZipFile(zpath) as z:old.extend(json.loads(z.read(n)) for n in z.namelist())
    assert len({r['taxon'] for r in old})==len(old)==820
    pending=set(read(parent.OUT/'queue.json')['remaining'])
    mat=read(parent.prev.previous.OUT/'material.json')
    exclude=set(mat['excluded_genera'])|{r['genus'] for r in mat['held']+mat['fit']}
    prior_out,prior_limit=parent.OUT,parent.LIMIT
    try:
        parent.OUT=OUT;parent.LIMIT=240
        with (OUT/'runtime.log').open('a',encoding='utf8') as log:
            def progress(msg):print(msg,file=log,flush=True);print(msg,flush=True)
            parent.inspect_sources(progress,old,exclude)
    finally:parent.OUT=prior_out;parent.LIMIT=prior_limit
    queue=read(OUT/'queue.json');assert pending<=set(queue['selected']+queue['remaining'])
    d=read(OUT/'directory.json')
    summary=read(OUT/'conclusion.json')
    summary.update(old_queue=len(pending),old_queue_processed=len(pending&set(queue['selected'])),
        last_rosaceae_page=d['pages'][-1]['page'],directory_complete=not d['pages'][-1]['next_page'],
        previous_independent_pairs=read(parent.OUT/'conclusion.json')['max_pairs'])
    save(OUT/'conclusion.json',summary)
    shutil.copyfile(parent.OUT/'questions.jsonl',OUT/'questions.jsonl')
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results','runtime.log':'log',
        'registration.json':'reproducibility','preflight.json':'reproducibility','centre-search.json':'reproducibility','queue.json':'reproducibility',
        'directory.json':'reproducibility','new-source-facts.zip':'reproducibility'}
    for dep in deps:shutil.copyfile(dep,OUT/dep.name);files[dep.name]='script' if dep==Path(__file__) else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','目录收尾和独立属数量已核对。')
    readback(center,OUT,RUN,receipt);print('Verified',receipt['receipt_sha256'],summary['max_pairs'],flush=True)


if __name__=='__main__':main()
