"""Fetch bounded, public first-party reference pages; record errors and check each redirect."""
from pathlib import Path
from urllib.parse import urlsplit,urljoin
from urllib.robotparser import RobotFileParser
from hashlib import sha256
from datetime import datetime,timezone
import json,sys,time,subprocess,re

D=Path(__file__).resolve().parents[2]/'tests/gpt5/result/apple_flesh_overlap_v1'
TMP=D/'review-temp'
UA='ChatGPT-User'
US='https://npgsweb.ars-grin.gov/gringlobal/descriptordetail?id=115045'
UK='https://www.nationalfruitcollection.org.uk/'
def read(p):return json.loads(p.read_text('utf8'))
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),'utf8')
def utc():return datetime.now(timezone.utc).isoformat()
def one(url,limit,form=None):
    opts=['curl.exe','--silent','--show-error','--connect-timeout','10','--max-time','28','--max-filesize',str(limit),'--user-agent',UA,
         '--write-out','\n%{http_code}\t%{redirect_url}\t%{content_type}']
    if form:opts+=['-H','Content-Type: application/x-www-form-urlencoded','--data-binary','@-']
    proc=subprocess.run([*opts,url],capture_output=True,input=form)
    if proc.returncode:raise ValueError('curl '+str(proc.returncode)+' '+proc.stderr.decode('utf8','replace')[:170])
    b,meta=proc.stdout.rsplit(b'\n',1);status,redir,typ=meta.decode('utf8').split('\t')
    return int(status),redir,typ,b
def policy(url):
    doc=D/'access-policy.json'; p=read(doc) if doc.exists() else {}
    host=urlsplit(url).netloc; ru='https://'+host+'/robots.txt'
    if host not in p:
        try:
            code,redir,mime,b=one(ru,512000)
            if redir and urlsplit(redir).hostname==urlsplit(ru).hostname: code,redir,mime,b=one(redir,512000)
            if code not in (200,404,410):raise ValueError('robots HTTP '+str(code))
            rules=b.decode('utf-8-sig','replace') if code==200 else ''
            if '<html' in rules.lower() or '<!doctype html' in rules.lower():raise ValueError('robots returns HTML')
            p[host]=dict(url=ru,time=utc(),status=code,rules=rules,sha=sha256(b).hexdigest())
        except Exception as e:p[host]=dict(url=ru,time=utc(),error=str(e))
        save(doc,p)
    if p[host].get('error'):return False,p[host]['error']
    rules=p[host]['rules']
    if len(rules.splitlines())==1 and 'User-agent:' in rules:
        # This publisher returns directives and comments flattened onto one physical line.
        rules='\n'.join(m.group(0) for m in re.finditer(r'(?:User-agent|Allow|Disallow|Crawl-delay):\s*[^\s#]+',rules,re.I))
    rp=RobotFileParser(ru);rp.parse(rules.splitlines())
    delay=rp.crawl_delay(UA) or 0
    if delay:
        log=D/'acquisitions.json'
        items=read(log).values() if log.is_file() else []
        times=[datetime.fromisoformat(x['utc']).timestamp() for x in items if urlsplit(x['request']).netloc==host]
        if times:time.sleep(max(0,delay+1-(time.time()-max(times))))
    return rp.can_fetch(UA,url),'explicit robots rules' if p[host]['rules'] else 'no published exclusion'

def fetch(k,url,form=None,limit=18*2**20):
    assert (D/'registration.json').is_file()
    TMP.mkdir(exist_ok=True);index=D/'acquisitions.json';index_data=read(index) if index.exists() else {}
    if k in index_data:return index_data[k]
    rec=dict(key=k,request=url,utc=utc(),method='POST published form' if form else 'GET',chain=[])
    try:
        for i in range(5):
            if urlsplit(url).scheme!='https':raise ValueError('non-HTTPS')
            ok,why=policy(url)
            if not ok:raise ValueError('policy unavailable or excludes route: '+why)
            code,redir,mime,body=one(url,limit,form)
            rec['chain'].append(dict(url=url,http=code,type=mime))
            if redir and code in (301,302,303,307,308):
                url=urljoin(url,redir);form=form if code in (307,308) else None;continue
            rec.update(status=code,final=url,mime=mime)
            if code==200:
                f=TMP/(k+'.bin');f.write_bytes(body)
                rec.update(bytes=len(body),sha=sha256(body).hexdigest())
            break
    except Exception as e:rec['error']=str(e)
    index_data[k]=rec;save(index,index_data)
    print(k,rec.get('status'),rec.get('bytes'),rec.get('error',''),flush=True)
    return rec

if __name__=='__main__':
    if len(sys.argv)==3:fetch(sys.argv[1],sys.argv[2])
    else:
        for k,u in [('us-descriptor',US),('uk-root',UK),('uk-collins',UK+'full2.php?fruit=apple&id=1204'),('uk-linda',UK+'full2.php?fruit=apple&id=3528')]:
            fetch(k,u)
