"""List only public aggregate metadata from the authors' THINGS OSF project."""
from urllib.request import urlopen,Request
from urllib.parse import urlparse
from collections import Counter
from hashlib import sha256
from io import StringIO
import csv,gzip,json,sys
from normed_object_names import OUT,checked_dir,save,read

API='https://api.osf.io/v2/nodes/jum2f/'
def get(url):
    with urlopen(Request(url,headers={'User-Agent':'AI2050 academic metadata audit'}),timeout=35) as r:return json.load(r)
def inventory():
    checked_dir(OUT,512*2**20,operation='获取作者命名数据目录，不下载图像或被试记录')
    project=get(API)['data'];lic=project['relationships'].get('license',{});rows=[];queue=[('',API+'files/osfstorage/?page[size]=100')]
    while queue:
        prefix,url=queue.pop()
        while url:
            page=get(url)
            for f in page['data']:
                a=f['attributes'];n=a['name'];path=prefix+n
                rows.append(dict(path=path,id=f['id'],size=a.get('size'),kind=a['kind'],hashes=a.get('extra',{}).get('hashes'),download=f['links'].get('download'),date=a.get('date_modified')))
                if a['kind']=='folder' and ((not prefix and n in ('01_image-level','02_object-level')) or (prefix and not any(x in n.lower() for x in ['participant','subject','raw','individual','picture','stimuli']))):
                    queue.append((path+'/',f['relationships']['files']['links']['related']['href']))
            url=page['links'].get('next')
    save(OUT/'source-catalog.json',dict(project=project['id'],name=project['attributes']['title'],license=lic,records=rows))
    print('\n'.join(f"{r['path']} {r['size']} {r['id']}" for r in rows if r['path'].startswith(('01_','02_')) or 'metadata' in r['path']),flush=True)

def schema():
    source=read(OUT/'source-catalog.json')
    license=get(source['license']['links']['related']['href'])['data']['attributes']
    specs={}
    for r in source['records']:
        if r['path'] not in ('01_image-level/_images-metadata_things.tsv','concepts-metadata_things.tsv','01_image-level/image-level_description.txt'):continue
        with urlopen(r['download'],timeout=60) as stream:
            specs[r['path']]=(stream.read() if r['path'].endswith('.txt') else stream.readline(64000)).decode('utf-8-sig')
    save(OUT/'source-schema.json',dict(license=license,specs=specs));print(license['name'],*specs.items(),sep='\n')

def source_tables():
    checked_dir(OUT,512*2**20,operation='保留作者资料中主物体命名及词义的必要字段')
    selected={'01_image-level/_images-metadata_things.tsv':['index','uniqueID','nameability_N-ratings','nameability_label1','nameability_alternative-label'],
              'concepts-metadata_things.tsv':['Word','uniqueID','WordNet ID','Wordnet ID2','Wordnet ID3','Wordnet ID4','Definition (from WordNet, Google, or Wikipedia)']}
    catalog=read(OUT/'source-catalog.json'); project=get(API)['data']['attributes']
    info=dict(project='jum2f',project_license=project.get('node_license'),license=read(OUT/'source-schema.json')['license']['name'],tables=[])
    for r in catalog['records']:
        if r['path'] not in selected:continue
        with urlopen(r['download'],timeout=90) as stream:raw=stream.read(r['size']+1)
        assert len(raw)==r['size'] and sha256(raw).hexdigest()==r['hashes']['sha256']
        tab=csv.DictReader(StringIO(raw.decode('utf-8-sig')),delimiter='\t')
        fname='local-image-labels.jsonl.gz' if r['path'].startswith('01_') else 'local-object-ids.jsonl.gz'
        count=0
        with gzip.open(OUT/fname,'wt',encoding='utf8') as out:
            for row in tab:
                sub={n:row[n] for n in selected[r['path']]};out.write(json.dumps(sub,ensure_ascii=False)+'\n');count+=1
        info['tables'].append(dict(file=fname,input=r,fields=selected[r['path']],rows=count))
        print(fname,count,flush=True)
    save(OUT/'source-files.json',info)
if __name__=='__main__':
    if sys.argv[1:] == ['schema']:schema()
    elif sys.argv[1:] == ['tables']:source_tables()
    else:inventory()
