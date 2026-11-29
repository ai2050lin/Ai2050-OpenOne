"""Fetch versioned Dryad inputs; verify deposited checksums before opening files."""
import hashlib
import io
import json
import subprocess
import zipfile
import xml.etree.ElementTree as ET

from eggshell_source_audit import OUT, file_sha, read, save

FILES = [('book.csv',2934514,'sha256','502f6c7f827b40eb3a993b81bd4a80314e6e892a4c831b83fbedbdae6ade79eb'),
         ('book-readme.md',2934529,'sha256','cf63f4e432061a8e59d31ec7dbaa1e6ac7f953752b4140c3e3d88dba2763eb69'),
         ('spectra.zip',90842,'md5','ce402bd5f806097e9cc92b2217f0b142')]
ARTICLES = {'book':'PMC10899274','spectra':'PMC4455735','maculation':'PMC2918502'}
MIRRORS={'book.csv':4447522,'spectra.zip':4938448}
FIG='https://journals.plos.org/plosone/article/file?type=supplementary&id=info:doi/10.1371/journal.pone.0012054.s001'
AUTHOR='https://www.tomasgrim.com/downloadfile2/101-hanley-et-al-biol-lett-2015-pdf'

def fetch(url):
    p=subprocess.run(['curl.exe','--silent','--show-error','--fail','--location','--proto','=https','--proto-redir','=https','--max-time','40','--max-filesize','12000000',url],capture_output=True)
    if p.returncode:
        raise OSError(p.stderr.decode(errors='replace').strip())
    return p.stdout

def acquire():
    assert (OUT/'history.json').exists()
    meta={}
    for name,ident,alg,want in FILES:
        attempts=[]
        urls=[]
        if name in MIRRORS:
            record=json.loads(fetch('https://zenodo.org/api/records/'+str(MIRRORS[name])))
            urls += [v['links']['self'] for v in record['files']]
        urls += [f'https://datadryad.org/downloads/file_stream/{ident}',f'https://datadryad.org/api/v2/files/{ident}/download']
        for url in urls:
            try:
                data=fetch(url)
                if hashlib.new(alg,data).hexdigest()!=want:
                    raise ValueError('Checksum mismatch')
            except (ValueError,OSError) as exc:
                attempts.append([url,str(exc)])
                continue
            (OUT/name).write_bytes(data)
            meta[name]=dict(url=url,sha256=file_sha(OUT/name),size=len(data),provider_checksum=want,prior_attempts=attempts)
            break
        if name not in meta:
            meta[name]=dict(attempts=attempts,provider_checksum=want,missing=True)
    for name,pmc in ARTICLES.items():
        url=f'https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML'
        if name=='spectra':
            meta['spectra-methods']=dict(author_url=AUTHOR,sha256=file_sha(OUT/'local-hanley-author.pdf'))
            continue
        try:
            data=fetch(url);root=ET.fromstring(data)
        except (ValueError,OSError,ET.ParseError) as e:
            meta[name+'-methods']=dict(url=url,missing=str(e),alternate='https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0012054')
            continue
        meta[name+'-methods']=dict(url=url,sha256=hashlib.sha256(data).hexdigest(),
            supplement=[(v.tag,v.get('{http://www.w3.org/1999/xlink}href'),''.join(v.itertext()).strip()[:240]) for v in root.iter() if v.tag in ('supplementary-material','media','ext-link') and (v.tag!='ext-link' or 'suppl' in str(v.attrib))])
        # Methods and supplementary asset inventory, excluding article result text.
        paragraphs=[]
        for sec in root.findall('.//body//sec'):
            title=''.join(sec.findtext('title',default='')).lower()
            if any(k in title for k in ('method','spectr','collection','data collection','measuring','data sampling')):
                paragraphs+=[' '.join(''.join(p.itertext()).split()) for p in sec.findall('.//p')]
        (OUT/(name+'-methods.txt')).write_text('\n\n'.join(dict.fromkeys(paragraphs)),encoding='utf8')
    taxurl='https://api.ebird.org/v2/ref/taxonomy/ebird?fmt=csv'
    try:
        tax=fetch(taxurl)
        if b'SCI_NAME' not in tax[:500] and b'sciName' not in tax[:500]:raise ValueError('No taxonomy header')
        (OUT/'taxonomy.csv').write_bytes(tax)
        meta['taxonomy.csv']=dict(url=taxurl,sha256=file_sha(OUT/'taxonomy.csv'),header=tax.splitlines()[0].decode('utf-8-sig'))
    except (ValueError,OSError) as e:
        meta['taxonomy.csv']=dict(url=taxurl,missing=str(e))
    meta['plos-phylogeny.pdf']=dict(url=FIG,sha256=file_sha(OUT/'plos-phylogeny.pdf'))
    save(OUT/'source-files.json',meta)
    for k,v in meta.items(): print(k,str(v)[:900],flush=True)
    if (OUT/'spectra.zip').exists():
        with zipfile.ZipFile(OUT/'spectra.zip') as z:
            print('ZIP inventory:',[(i.filename,i.file_size) for i in z.infolist()][:15],flush=True)
    if (OUT/'book.csv').exists():print('book header:',(OUT/'book.csv').read_bytes().splitlines()[0],flush=True)

if __name__=='__main__':acquire()
