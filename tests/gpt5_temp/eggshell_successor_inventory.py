"""Record only the published filenames and headers, without opening any outcome."""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
from eggshell_sources import fetch, OUT, save

meta=json.loads(fetch('https://api.figshare.com/v2/articles/9745109'))
file=meta['files'][0];files=[]
info=dict(doi=meta['doi'],name=file['name'],bytes=file['size'],provider_md5=file['computed_md5'],
          scope='Public filenames and headers only; no new species outcomes scored',attempts=[])
for url in dict.fromkeys(['https://figshare.com/ndownloader/files/'+str(file['id']),file['download_url']]):
    try:
        data=fetch(url)
    except OSError as exc:
        info['attempts'].append([url,str(exc)])
        continue
    if hashlib.md5(data).hexdigest()!=file['computed_md5']:
        info['attempts'].append([url,'Returned bytes did not match the published MD5; contents excluded'])
        continue
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for member in z.infolist():
            n=member.filename
            if n.startswith('__MACOSX/') or member.is_dir():continue
            with z.open(member) as f:
                header=f.readline(400).decode('utf-8-sig',errors='replace').strip() if n.lower().endswith(('.csv','.tsv')) else ''
            files.append(dict(name=n,size=member.file_size,header=header))
    info.update(url=url,sha256=hashlib.sha256(data).hexdigest())
    break
info['files']=files;save(OUT/'successor-inventory.json',info)
print('Verified successor files:',[(v['name'],v['header'][:120]) for v in files][:16],flush=True)
