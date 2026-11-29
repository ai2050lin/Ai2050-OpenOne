"""Discover registered alias tests and stage versioned, public annotation metadata."""
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen, Request
import json
import sys

from within_class_colour import ROOT, OUT as SIB, SOURCE, Client, checked_dir, read, file_sha, save
from sibling_colour_capacity import OUT as CAP
from sibling_colour_margin import OUT as MARGIN

D=CAP.parent/'flickr_artifact_alias_capacity_v1'
DUAL=CAP.parent/'dual_name_identity_colour_v1'
METHOD='flickr30k-box-dual-name-colour-coverage.v1'
WHY='在新来源中按同一照片、同一指代链和同一单框对齐不同描述者的两个物名与色词，直接检验跨别名颜色预测所需的新制品家族容量。'
REPO='BryanPlummer/flickr30k_entities'
PARENTS=[(DUAL,['protocol.json','conclusion.json','history.json']),
         (SIB,['matching-before-outcomes.json','protocol.json']),
         (SOURCE,['questions.jsonl','protocol.json','external-inventory.json']),
         (CAP,['protocol.json','conclusion.json']),
         (MARGIN,['protocol.json','conclusion.json','material.json'])]


def history(token):
    checked_dir(D,420*2**20,operation='查重并准备同实物双名标注')
    c=Client(token_file=token)
    terms=[('method',METHOD),('q','Flickr30K'),('q','同物双真名'),('q','别名'),('q','非植物'),('q','跨问法')]
    matches=[]
    for k,val in terms:
        r=c.request('/runs?'+urlencode({k:val,'limit':16}))
        matches.append(dict(term=val,total=r['total'],ids=[x['id'] for x in r['items']]))
    assert not matches[0]['total']
    parents={}
    for folder,names in PARENTS:
        rid=read(folder/'conclusion.json')['run']
        ack=c.request('/runs/'+rid+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles']
        hashes={a['name']:a['sha256'] for a in ack['artifacts'] if a['name'] in names}
        assert set(hashes)==set(names) and all(file_sha(folder/n)==v for n,v in hashes.items())
        parents[folder.name]=dict(id=rid,receipt=ack['receipt_sha256'],files=hashes)
    src=read(SOURCE/'protocol.json')['acquisition']
    ids=[];offset=0
    while True:
        res=c.request('/runs?'+urlencode(dict(snapshot=src['model_snapshot'],limit=30,offset=offset)))
        for r in res['items']:
            a=r['plan']['acquisition']
            ids.append(dict(id=r['id'],dataset=r['plan']['dataset']['id'],title=r['plan']['title'],
                tokenizer=a['tokenizer_sha256'],generation=a['generation']))
        offset+=len(res['items'])
        if offset>=res['total']:break
        assert res['items']
    assert len({r['id'] for r in ids})==len(ids)==res['total']
    save(D/'history.json',dict(matches=matches,parents=parents,catalog=ids,model=src['model_snapshot'],
        tokenizer=src['tokenizer_sha256'],new_validation=WHY))
    print('Prior queries',[(r['term'],r['total']) for r in matches],len(ids),'model registrations',flush=True)


def get(url):
    return urlopen(Request(url,headers={'User-Agent':'AI2050-colour-study/1','Accept-Encoding':'identity'}),timeout=55)


def fetch():
    checked_dir(D,420*2**20,operation='下载项目作者公开的标注元数据')
    assert (D/'history.json').is_file()
    source_file=D/'source.json'
    if source_file.is_file():
        old=read(source_file)
        if all(file_sha(D/n)==v['sha256'] for n,v in old['files'].items()):return
    revision='68b3d6f12d1d710f96233f6bd2b6de799d6f4e5b'
    assert len(revision)==40 and all(c in '0123456789abcdef' for c in revision)
    files={}
    for name in ('annotations.zip','train.txt','UNRELATED_CAPTIONS','README.md'):
        url=f'https://raw.githubusercontent.com/{REPO}/{revision}/{name}'
        temp=D/(name+'.part')
        with get(url) as src,temp.open('wb') as dst:
            count=0
            while chunk:=src.read(1024*1024):
                count+=len(chunk)
                if count>150*2**20:raise ValueError('Source exceeds frozen resource budget')
                dst.write(chunk)
        temp.replace(D/name)
        files[name]=dict(bytes=count,sha256=file_sha(D/name),url=url)
        print('Public source',name,count,flush=True)
    save(source_file,dict(revision=revision,files=files,source='Flickr30K Entities (Plummer et al., 2015, 2017); original captions Young et al., 2014',
        limitations='Only author-published annotations; distinct caption indexes, no per-person IDs. Do not copy images or entire captions to the centre. Archive derived phrase indices, chain, boxes, normalized noun and colour and hashes for re-extraction.'))


if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='fetch':fetch()
    else:raise ValueError('history or fetch')
