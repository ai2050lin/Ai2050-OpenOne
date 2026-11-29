"""Check source identities and stage only numeric table rows for the cooking-colour experiment."""
from pathlib import Path
import hashlib,io,json,re,sys,unicodedata
from urllib.request import Request,urlopen
from urllib.parse import urlencode
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from dual_name_identity_colour import Client,checked_dir,read,save,file_sha
OUT=ROOT/'tests/gpt5/result/vegetable_process_colour_v1'
URLS={
    '2008':['https://pubs.acs.org/doi/pdf/10.1021/jf072304b','https://www.greenme.com.br/wp-content/uploads/2015/05/Physicochemical-and-nutritional-qualities-of-vegetables-are-deeply-modified-by-domestic-cooking.pdf'],
    '2024':['https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11311475/fullTextXML','https://www.ebi.ac.uk/europepmc/webservices/rest/MED/39123597/fullTextXML']}
def history(token):
    checked_dir(OUT,100*2**20,operation='冻结受控热处理色度资料')
    cl=Client(token_file=token);hits=[]
    for typ,t in [('method','vegetable-thermal-colour-reference.v1'),('q','烹调'),('q','色度'),('q','同一常见物名'),('q','成熟状态')]:
        x=cl.request('/runs?'+urlencode({typ:t,'limit':50}));hits.append(dict(term=t,total=x['total'],runs=[(r['id'],r.get('plan',{}).get('title'),r.get('reason')) for r in x['items']]))
    assert hits[0]['total']==0
    prior=read(OUT.parent/'vaw_colour_polarity_v1/closeout.json');ack=cl.request('/runs/'+prior['run']+'/receipt?verify=true');assert ack['readback_verified'] and ack['receipt_sha256']==prior['receipt']
    save(OUT/'history.json',dict(hits=hits,parent=prior['run'],receipt=prior['receipt'],new='按实际热处理而非外观定义状态，在不同实验条件与部位核对同一蔬菜的 L*a*b* 改变，保留缺人类色词的原因。'))
    print([(h['term'],h['total']) for h in hits])

def extract(year,raw):
    if year=='2008':
        from handbook_streak_registry import PdfReader,pypdf
        pdf=PdfReader(io.BytesIO(raw));identity=pdf.pages[0].extract_text();assert 'jf072304b' in identity.lower() and 'Miglio' in identity
        for page_no,p in enumerate(pdf.pages,1):
            page=p.extract_text(extraction_mode='layout')
            if 'Color Determination Values' not in page:continue
            rows=[line.strip() for line in page.splitlines() if re.match(r'^\s*[Lab]\s*\*\s+[-−(0-9]',line)]
            if len(rows)==9:return dict(page=page_no,rows=rows,doi='10.1021/jf072304b',table='1',parser=pypdf.__version__)
        raise ValueError('Nine printed CIELAB coordinate rows not identified')
    doc=ET.fromstring(raw);assert doc.findtext(".//article-id[@pub-id-type='pmc']") in ('11311475','PMC11311475') or doc.findtext(".//article-id[@pub-id-type='pmid']")=='39123597'
    tables=[t for t in doc.iter('table-wrap') if 'vegetable color of raw and cooked samples' in ' '.join(t.find('caption').itertext()).lower()]
    assert len(tables)==1;t=tables[0]
    vals=[[(' '.join(''.join(cell.itertext()).split()),int(cell.get('rowspan','1'))) for cell in tr if cell.tag in ('td','th')] for tr in t.findall('.//tr')]
    return dict(rows=vals,doi=doc.findtext(".//article-id[@pub-id-type='doi']"),table=t.findtext('label'),license='CC BY 4.0')

def collect():
    import os
    w=Path(os.environ['AI2050_TEST_WORK_DIR'])
    registered=read(w.parent.parent/'routine'/w.name/'review.json')
    assert (OUT/'history.json').is_file() and registered['server_run_id'] and Path(registered['scratch']).resolve()==w.resolve()
    sources={}
    for yr,urls in URLS.items():
        attempts=[];table=None
        for u in urls:
            try:
                with urlopen(Request(u,headers={'User-Agent':'AI2050 scientific colour dataset review'}),timeout=16) as resp:data=resp.read(5*2**20+1)
                assert len(data)<=5*2**20;table=extract(yr,data)
                sources[yr]=dict(url=u,sha256=hashlib.sha256(data).hexdigest(),table=table,attempts=attempts)
                break
            except Exception as e:attempts.append(dict(url=u,error=str(e)[:200]))
        if not table:sources[yr]=dict(url=None,attempts=attempts,missing='published table could not be verified')
        save(OUT/'source-fields.json',sources);print(yr,str(sources[yr])[:420],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    else:collect()
