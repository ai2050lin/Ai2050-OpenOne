"""Read cached workbook values and source coordinates without executing spreadsheets."""
import hashlib
import json
import re
import subprocess
import struct
import zipfile
from xml.etree import ElementTree as ET
from eggshell_sources import fetch
from egg_clutch_identity import OUT,read,save,file_sha

S='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
OD='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
N=lambda t:'{'+S+'}'+t
def sheets(path):
    with zipfile.ZipFile(path) as z:
        strs=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')):
                strs.append(''.join(n.text or '' for n in si.iter(N('t'))))
        workbook=ET.fromstring(z.read('xl/workbook.xml'));rels={r.get('Id'):r.get('Target') for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        for s in workbook.find(N('sheets')):
            name=s.get('name');rel=rels[s.get('{'+OD+'}id')]
            loc=rel.lstrip('/') if rel.startswith('/') else 'xl/'+rel
            root=ET.fromstring(z.read(loc));out=[]
            for row in root.iter(N('row')):
                vals={}
                for cell in row.iter(N('c')):
                    typ=cell.get('t');val=cell.findtext(N('v'))
                    if typ=='s' and val is not None:val=strs[int(val)]
                    if typ=='inlineStr':val=''.join(t.text or '' for t in cell.iter(N('t')))
                    if val is not None and val!='':vals[re.match('[A-Z]+',cell.get('r'))[0]]=val
                if vals:out.append((int(row.get('r')),vals))
            yield name,out

def acquire():
    assert (OUT/'history.json').is_file()
    v=json.loads(fetch('https://datadryad.org/api/v2/versions/145443/files'))['_embedded']['stash:files']
    record=json.loads(fetch('https://zenodo.org/api/records/5542930'))
    handles={x['key']:x for x in record['files']};src={}
    for f in v:
        n=f['path'];assert '/' not in n
        m=handles[n];data=fetch(m['links']['self'])
        assert len(data)==f['size'] and hashlib.new(f['digestType'].replace('-',''),data).hexdigest()==f['digest']
        assert 'md5:'+hashlib.md5(data).hexdigest()==m['checksum']
        (OUT/n).write_bytes(data)
        src[n]=dict(url=m['links']['self'],dryad=f['_links']['self']['href'],sha256=file_sha(OUT/n),bytes=len(data),digest=f['digest'],algorithm=f['digestType'])
        for sheet,rows in sheets(OUT/n):
            # Only display the first populated row, before viewing field outcomes.
            print(n,sheet,len(rows),'header',str(rows[0] if rows else None)[:1200],flush=True)
    related=json.loads(fetch('https://zenodo.org/api/records/5542684'))
    src['companion']={'title':related['metadata']['title'],'doi':related['doi'],'files':[(f['key'],f['size'],f['checksum']) for f in related['files']]}
    save(OUT/'sources.json',src)
def companion():
    record=json.loads(fetch('https://zenodo.org/api/records/5542684'))
    meta={}
    for f in record['files']:
        name=f['key'];url=f['links']['self']
        if name=='EvoEggPhotos.zip':
            p=subprocess.run(['curl.exe','-fsSL','--proto','=https','--proto-redir','=https','--max-time','30','--range','-65536','--max-filesize','70000','-w','%{http_code}',url],capture_output=True,check=True)
            assert p.stdout[-3:]==b'206';b=p.stdout[:-3]
            e=b.rfind(b'PK\x05\x06');_,_,_,_,num,sz,off,_=struct.unpack_from('<4s4H2IH',b,e)
            assert off+sz+22==f['size'] and sz<=e
            k=e-sz;photos=[]
            for i in range(num):
                assert b[k:k+4]==b'PK\x01\x02'
                n,x,c=struct.unpack_from('<HHH',b,k+28)
                photos.append(b[k+46:k+46+n].decode());k+=46+n+x+c
            assert k==e
            save(OUT/'photo-directory.json',dict(url=url,entries=photos,zip_size=f['size'],central_directory_sha=hashlib.sha256(b[e-sz:e]).hexdigest(),downloaded='ZIP directory only; no pixel values'))
            continue
        p=subprocess.run(['curl.exe','-fsSL','--proto','=https','--proto-redir','=https','--max-time','120','--max-filesize','19000000',url],capture_output=True,check=True)
        data=p.stdout
        assert len(data)==f['size'] and 'md5:'+hashlib.md5(data).hexdigest()==f['checksum']
        fn='companion-readme.txt' if name=='readMe.txt' else name
        (OUT/fn).write_bytes(data);meta[fn]=dict(url=url,sha256=file_sha(OUT/fn),md5=f['checksum'],size=len(data))
    save(OUT/'spectra-source.json',meta)
    with zipfile.ZipFile(OUT/'cleaned-ttt-spec-files.zip') as z:
        names=[n for n in z.namelist() if n.lower().endswith('.ttt')]
        print('Spectrum file headers',len(names),names[:3],flush=True)
        first=z.read(names[0]).splitlines()
        print('Schema',first[:7], 'line count',len(first),flush=True)

if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='companion':companion()
    else:acquire()
