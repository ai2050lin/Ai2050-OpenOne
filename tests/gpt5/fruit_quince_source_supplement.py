"""Read a missing ripe-colour reference from the same published article at either author/publisher."""
from io import BytesIO
from pathlib import Path
import hashlib
import os
import re
import shutil
import sys
from urllib.parse import urlencode
import fruit_pair_visible_part_audit as audit
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,
                                         read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

OUT=audit.OUT.parent/'fruit_quince_source_supplement_layout_v1'
RUN='fruit-quince-ripe-source-layout-v1'
METHOD='fruit-quince-ripe-source-layout.v1'
URLS=['https://www.ars.usda.gov/ARSUserFiles/20721500/Postman/Postman.2009.UnappreciatedQuince.Arnoldia67%281%29.pdf',
      'https://arboretum.harvard.edu/wp-content/uploads/2020/06/2009-67-1-Arnoldia.pdf']
RULE='Resolve only the missing Pseudocydonia sinensis ripe-body corroboration in the preceding material review. These two URLs are mirrors of Joseph Postman, The Unappreciated Quince, Arnoldia 67(1), 2009; count as one article. Require the species section, yellow pome and fall ripening in that section, on the same PDF page. Preserve page and document hash. No other labels changed. Because the other three available genus edges share Crataegus and the independent fourth involves appendages, one corroborated original pair suffices to meet the previous upper bound of one for this material, never the target of twelve.'


def main():
    checked_dir(OUT,12*2**20,operation='补读木瓜成熟果体颜色的独立文献')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    origin=audit.inventory.verify(cli,audit.OUT,audit.RUN,['conclusion.json','protocol.json','questions.jsonl','case_results.jsonl'])
    old_dir=audit.OUT.parent/'fruit_quince_source_supplement_v1'
    first=audit.inventory.verify(cli,old_dir,'fruit-quince-ripe-source-supplement-v1',['case_results.jsonl','conclusion.json','protocol.json'])
    expected=next(r['file_sha256'] for r in lines(old_dir/'case_results.jsonl') if r['url']==URLS[0])
    rule=dict(rule=RULE,urls=URLS,parent=origin,initial_extraction=first,primary_pdf_sha=expected,
              change='Use PDF layout reading order; keep species, page and textual criteria unchanged.')
    if not (OUT/'registration.json').exists():
        history={}
        for k,v in [('method',METHOD),('q','成熟果色'),('q','成熟阶段')]:
            res=cli.request('/runs?'+urlencode({k:v,'limit':100}));history[v]=dict(total=res['total'],ids=[i['id'] for i in res['items']])
        if history[METHOD]['total']:raise ValueError('Existing review')
        save(OUT/'centre-search.json',history)
        p=read(audit.OUT/'protocol.json')
        p.update(title='补核木瓜成熟果体颜色的一手树木园文献',objective=RULE,principle='Verify the species-specific passage in a separately authored arboretum publication.',
            criteria='All three markers refer to the same species passage before promoting a pair.',
            analysis=dict(method_version=METHOD,selection=rule,code_sha256=file_sha(Path(__file__)),scoring_sha256=digest(rule),required_artifact_roles=['questions','case_results','protocol','results','log','script','reproducibility']))
        validate_plan(p);c=cli.preflight(p)
        assert any(a['run_id']==audit.RUN and 'same_acquisition_key' in a['reasons'] for a in c['matches'])
        save(OUT/'protocol.json',p);save(OUT/'preflight.json',c)
        save(OUT/'registration.json',cli.start(c,RUN,'analysis_only','补齐缺失的独立成熟果色依据，复用原配对与核查。',audit.RUN))
    assert read(OUT/'protocol.json')['analysis']['code_sha256']==file_sha(Path(__file__))
    previous=read(audit.OUT/'conclusion.json')
    assert previous['individually_supported_lower']==0 and previous['genus_graph_upper']==1
    records={r['taxon']:r for r in lines(audit.OUT/'case_results.jsonl')}
    assert records['Crataegus aestivalis']['ripe_body_supported'] and records['Pseudocydonia sinensis']['ncstate_descriptor_match']
    if os.environ.get('AI2050_PURE_PDF_SITE'):sys.path.append(os.environ['AI2050_PURE_PDF_SITE'])
    import pypdf
    results=[]
    for url in URLS:
        item=dict(url=url,supported=False)
        try:
            r=audit.inventory.parent.bot.source.request(url);r.raise_for_status()
            item.update(url_final=r.url,file_sha256=hashlib.sha256(r.content).hexdigest(),parser='pypdf layout '+pypdf.__version__)
            if url==URLS[0] and item['file_sha256']!=expected:raise ValueError('Primary publication changed')
            assert r.content.startswith(b'%PDF')
            for i,page in enumerate(pypdf.PdfReader(BytesIO(r.content)).pages):
                s=re.sub(r'\s+',' ',page.extract_text(extraction_mode='layout')).casefold()
                species=s.find('pseudocydonia sinensis')
                if species<0:continue
                for hit in re.finditer(r'yellow\s+pome',s):
                    if 0<=hit.start()-species<=1300 and re.search(r'ripens? in the fall',s[hit.start():hit.end()+100]):
                        item.update(supported=True,page_one_based=i+1,evidence='Pseudocydonia sinensis section: yellow pome; ripens in the fall.')
                        break
                if item['supported']:break
        except Exception as exc:item['missing']=type(exc).__name__+' '+str(exc)
        results.append(item)
        if item['supported']:break
    lower=int(any(v['supported'] for v in results))
    write_questions(OUT/'case_results.jsonl',results)
    save(OUT/'conclusion.json',dict(independently_supported_mature_pairs=lower,genus_graph_upper=1,required=12,gate=False,new_gpu_seconds=0))
    (OUT/'runtime.log').write_text('Checked PDF section, fruit body and maturity; mirrors of one article counted once.\n',encoding='utf8')
    shutil.copyfile(__file__,OUT/Path(__file__).name);shutil.copyfile(audit.OUT/'questions.jsonl',OUT/'questions.jsonl')
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results','runtime.log':'log',Path(__file__).name:'script',
           'preflight.json':'reproducibility','centre-search.json':'reproducibility','registration.json':'reproducibility'}
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','成熟木瓜黄色梨果资料补核。')
    readback(center,OUT,RUN,rec);print('Verified',rec['receipt_sha256'],results)


if __name__=='__main__':main()
