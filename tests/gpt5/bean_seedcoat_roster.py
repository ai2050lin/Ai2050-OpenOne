"""Verify the registered run, then acquire one public NCSU roster if permitted."""
from datetime import datetime,timezone
from hashlib import sha256
import sys
import subprocess
from urllib.parse import urlsplit,urljoin
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from urllib.robotparser import RobotFileParser
from bean_seedcoat_material import OUT,PREVIOUS,ENTRY,ROSTER,METHOD,Client,read,save,file_sha,checked_dir

AGENT='ChatGPT-User'
def public_page(url):
    res=subprocess.run(['curl.exe','--silent','--show-error','--location','--max-time','35',
        '--max-filesize','4194304','--user-agent',AGENT,'--write-out','\n%{http_code}\t%{url_effective}',url],
        check=True,capture_output=True).stdout
    data,meta=res.rsplit(b'\n',1)
    code,final=meta.decode().split('\t')
    assert urlsplit(final).netloc==urlsplit(url).netloc
    return int(code),final,data

def acquire(token):
    checked_dir(OUT,48*2**20,operation='核验冻结菜豆名录')
    c=Client(token_file=token)
    old=read(PREVIOUS/'closeout.json'); h=read(OUT/'history.json')
    assert c.request('/runs/'+old['run']+'/receipt?verify=true')['receipt_sha256']==h['parent_receipt']==old['receipt']
    p=read(OUT/'protocol.json');rid=read(OUT/'registration.json')['id']
    r=c.request('/runs/'+rid)
    assert r['plan']['dataset']==p['dataset'] and r['plan']['analysis']==p['analysis']
    assert p['dataset']['content_sha256']==file_sha(OUT/'questions.jsonl')
    assert p['dataset']['split_manifest_sha256']==file_sha(OUT/'frame.json')
    assert p['entrypoint_sha256']==file_sha(ENTRY)==file_sha(OUT/'test.py')
    save(OUT/'resume.json',dict(run=rid,parent=old['run'],receipt=old['receipt'],status=r.get('status'),sha=file_sha(OUT/'protocol.json'),time=datetime.now(timezone.utc).isoformat()))
    url=urljoin(ROSTER,'/robots.txt')
    code,_,raw=public_page(url)
    assert code in (200,404)
    if code==404:raw=b''
    robot=RobotFileParser(url);robot.parse(raw.decode('utf8','replace').splitlines())
    allowed=robot.can_fetch(AGENT,ROSTER)
    save(OUT/'policy.json',dict(robots=url,status=code,body=raw.decode('utf8','replace'),allowed=allowed,agent=AGENT))
    if not allowed:
        print('Directory disallowed; enumeration unknown.',flush=True);return
    status,final,body=public_page(ROSTER)
    assert status==200 and len(body)<4*2**20
    save(OUT/'source.json',dict(request=ROSTER,url=final,http=status,bytes=len(body),sha256=sha256(body).hexdigest(),
         time=datetime.now(timezone.utc).isoformat()))
    tmp=OUT/'review-temp';tmp.mkdir(exist_ok=True);(tmp/'roster.html').write_bytes(body)
    print('Verified registration and parent. Roster downloaded:',len(body),'bytes',flush=True)

if __name__=='__main__':
    acquire(sys.argv[1])
