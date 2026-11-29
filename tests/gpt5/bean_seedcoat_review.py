"""Cross-check the 299 row anchors and archive the next-method metadata query."""
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
import json, sys,re
D=Path(__file__).resolve().parents[2]/'tests/gpt5/result/bean_seedcoat_material_v1'

def review():
    from lxml import html
    original=(D/'review-temp/roster.html').read_bytes()
    doc=html.fromstring(original.decode('utf8'))
    ps=[' '.join(p.text_content().split()) for p in doc.xpath('//div[@class="entry-content"]/p')][2:]
    ps=[x for x in ps if x]
    cases=[json.loads(l) for l in (D/'case_results.jsonl').read_text('utf8').splitlines()]
    matched=0
    for r in cases:
        for h in r['headings']:
            s=ps[h['no']-1]
            assert s.startswith(h['name']) and sha256(s.encode('utf8')).hexdigest()==h['sha']
            matched+=1
    assert len(ps)==matched==299
    cs=json.loads((D/'class-check.json').read_text('utf8'))['rows']
    rep=dict(roster_paragraphs=len(ps),case_ids=len(cases),independent_parser_matches=matched,
       colour_classes_with_two_or_more=[x['market'] for x in cs if x['n']>=2],
       negative_cases={k:next(r['case_id'] for r in cases if r['noun']==n) for k,n in [('seed_eye','Aresteuben'),('two_distinct_seed_colours','Violeta'),('shade_unpooled','Swan Valley'),('pod_colour','Romar'),('interspecies_pedigree','Nebraska No. 1'),('colliding_code','Focus')]},
       publication_note='NCSU 1999 List 24 PDF page 4, printed p766: inspected image, Lakeland (Agri-I), Gentec and navy bean appear in same entry; not independent of later NCSU compiled list. Canada 2011 table values checked in indexed original; direct PDF returned archived notice. FAO page 3 direct text verified, seed lot identity not generalized.',
       missing_native='no model input was run; no model answers, tokens, attention or MLP measurement')
    (D/'independent-check.json').write_text(json.dumps(rep,ensure_ascii=False,indent=2),'utf8')

def next_scope(token):
    from urllib.parse import urlencode
    from bean_seedcoat_material import Client,save
    cc=Client(token_file=token)
    queries=[]
    for k,term in [('method','apple-flesh-independent-collection-overlap.v1')]+[('q',s) for s in ['苹果果肉','苹果','National Fruit Collection','GRIN','flesh colour','apple flesh','近类异色','肉色']]:
        r=cc.request('/runs?'+urlencode({k:term,'limit':100}))
        queries.append(dict(field=k,term=term,total=r['total'],items=[(v['id'],v['plan']['title']) for v in r['items']]))
    save(D/'next-history.json',dict(time=datetime.now(timezone.utc).isoformat(),queries=queries,scope='metadata only; not a new run or new observations',
        sources=['https://npgsweb.ars-grin.gov/gringlobal/descriptordetail?id=115045','https://www.nationalfruitcollection.org.uk/full2.php?fruit=apple&id=3528'],
        purpose='Cross collection identity and measured edible flesh at maturity, excluding skin/tinge/colour names; reuse existing UK pear and produce strata, not an expanded field-data claim.'))
    print([(q['term'],q['total']) for q in queries],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='next':next_scope(sys.argv[2])
    else:review()
