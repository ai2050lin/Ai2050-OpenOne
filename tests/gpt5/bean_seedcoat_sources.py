"""Check supporting public references and render two local source pages for visual audit."""
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin,urlsplit
from urllib.robotparser import RobotFileParser
from collections import defaultdict
from hashlib import sha256
import json,re,subprocess,tempfile

D=Path(__file__).resolve().parents[2]/'tests/gpt5/result/bean_seedcoat_material_v1'
TMP=D/'review-temp'

def get(url,cookies=None):
    session=['--cookie',str(cookies),'--cookie-jar',str(cookies)] if cookies is not None else []
    r=subprocess.run(['curl.exe','--silent','--show-error','--location','--max-time','30','--max-filesize','16777216','--user-agent','ChatGPT-User',*session,'--write-out','\n%{http_code}\t%{url_effective}',url],capture_output=True,check=True)
    data,metadata=r.stdout.rsplit(b'\n',1);status,final=metadata.decode().split('\t')
    assert urlsplit(final).netloc==urlsplit(url).netloc,'redirect to different host'
    return int(status),data

def fetch():
    import pypdfium2 as pdf
    sources=json.loads((D/'sources.json').read_text('utf8'));capture={}; policies={}
    checks={'list24':('Lakeland (Agri-I)',),'harrow':('Harofleet','Harokent','1983'),'canada':('Harofleet','Harokent'),'enola':('Enola','209549')}
    for key,words in checks.items():
        url=sources[key]['url'];ru=urljoin(url,'/robots.txt')
        entry={'url':url,'policy':ru,'scope':'supporting identity or market reference; independent phenotyping uncertain'}
        capture[key]=entry
        try:
            if ru not in policies:
                status,body=get(ru)
                assert status in (200,404),status
                policies[ru]=dict(status=status,body=body.decode('utf8','replace')[:15000] if status==200 else '')
            rb=RobotFileParser(ru);rb.parse(policies[ru]['body'].splitlines())
            if not rb.can_fetch('ChatGPT-User',url):
                entry['status']='source access excluded, previously indexed reference only';continue
            with tempfile.TemporaryDirectory(dir=TMP) as session_dir:
                jar=Path(session_dir)/'cookies'
                status,data=get(url,jar)
                if not data.startswith(b'%PDF') and ('href="'+url+'"').encode() in data:
                    status,data=get(url,jar)
            if status!=200 or not data.startswith(b'%PDF'):
                entry.update(status='direct PDF not obtained',http=status,returned='archived publication notice' if b'archive' in data.lower() else 'non-PDF')
                continue
            keyhash=sha256(data).hexdigest()
            doc=pdf.PdfDocument(data);matches=[]
            for idx,page in enumerate(doc):
                text=page.get_textpage().get_text_bounded().casefold().replace('\r','').replace('\n',' ')
                if all(w.casefold() in text for w in words):
                    matches.append(idx+1)
                    if len(matches)==1 and key in ('harrow','list24'):
                        f=TMP/(key+'.png');page.render(scale=1.6).to_pil().save(f)
                        entry['local_review_render_sha']=sha256(f.read_bytes()).hexdigest()
            entry.update(status='retrieved',sha256=keyhash,bytes=len(data),pdf_pages=len(doc),matching_pages=matches,needles=words)
        except Exception as e:entry.update(status='direct source not verified',error=str(e)[:180])
        print(key,entry.get('status'),entry.get('matching_pages'),flush=True)
    (D/'source-checks.json').write_text(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),policies=policies,sources=capture),ensure_ascii=False,indent=2),'utf8')

if __name__=='__main__':fetch()
