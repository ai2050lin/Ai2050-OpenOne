"""Read the NEI Object Info archive, with no requests for photographs or masks."""
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from urllib.request import Request,urlopen
from zipfile import ZipFile
import subprocess
from typical_photo_conflict import OUT,save

URL='https://neicommonsfiles.nei.nih.gov/public/publicFolder.nei?displayName=ImageNamesAndGroups.zip&fileName=objectcolor%2FImageNamesAndGroups.zip'
PAGE='https://neidatacommons.nei.nih.gov/perception-cognition-and-action/object-color-statistics'

def acquire():
    try:
        with urlopen(Request(URL,headers={'User-Agent':'AI2050 research, object metadata only'}),timeout=30) as response:
            data=response.read(5_000_001)
    except OSError as exc:
        p=subprocess.run(['curl.exe','--silent','--show-error','--fail','--location','--proto','=https',
            '--proto-redir','=https','--max-time','40','--max-filesize','5000000',URL],capture_output=True)
        if p.returncode:
            save(OUT/'nei-source.json',dict(source=PAGE,metadata_url=URL,available=False,first_error=str(exc),system_https=p.stderr.decode(errors='replace')[:500],
                scope='Official metadata request failed; no photographic material or image-label counts used.'))
            print('No verified NEI file',p.returncode);return
        data=p.stdout
    if len(data)>5_000_000:raise ValueError('Metadata exceeds declared resource budget')
    with ZipFile(BytesIO(data)) as z:
        tables=[i for i in z.infolist() if not i.is_dir() and '__MACOSX/' not in i.filename and not PurePosixPath(i.filename).name.startswith('.') and i.filename.lower().endswith(('.csv','.txt'))]
        if len(tables)!=1:raise ValueError(str([i.filename for i in z.infolist()]))
        content=z.read(tables[0])
        (OUT/'local-nei-labels.txt').write_bytes(content)
        save(OUT/'nei-source.json',dict(source=PAGE,metadata_url=URL,archive_sha=sha256(data).hexdigest(),table=tables[0].filename,
            table_bytes=len(content),table_sha=sha256(content).hexdigest(),scope='Public Object Info metadata only, for research. Photos and foreground masks not downloaded or redistributed.'))
        print(tables[0].filename,len(content),repr(content[:360]))
if __name__=='__main__':acquire()
