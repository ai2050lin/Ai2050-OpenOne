"""WordNet 3.0 Princeton University. Join by exact accepted species alone. No raw gloss export."""
import p4524_base
from p4536_base import *
import zipfile,re
WN36=R36.parent/'within_class_color_v1'
WNZIP='cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'
WNLIC='7731175a77952e259390b496fab905e57118b8d19ad3a8383c67eee724ff443f'
def licence36(root):
    orig=WN36/'wordnet-license.txt';dst=root/'local/wordnet-license.txt'
    need(file_sha(orig)==WNLIC,'license')
    if sys.argv[1]=='local':dst.write_bytes(orig.read_bytes())
    need(file_sha(dst)==WNLIC,'license copy')
def allowed36(v):
    # Known non-flowering families and potential color morphemes are not automatically admissible.
    return (v['family']not in {'Pinaceae','Cupressaceae','Taxaceae','Ephedraceae','Ginkgoaceae','Cycadaceae','Zamiaceae','Taxodiaceae','Araucariaceae','Podocarpaceae','Gnetaceae'}
        and not re.search('amethy|caesiu|purpure|violace|ochrol|vinace|albid|auranti|lilac|lavend|atropurp',v['taxon'].lower()))
def lex36(q,log):
    licence36(W36);need(file_sha(WN36/'wordnet.zip')==WNZIP,'WordNet 3.0')
    src={x['taxon']:x for x in readcsv16(A35) if allowed36(x)}
    canon=inv.mat.canon;codes,allnames,syn=catalogue35()
    seen,_=histories35();tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    lex=defaultdict(set);plant=defaultdict(list)
    with zipfile.ZipFile(WN36/'wordnet.zip')as z:
        need('20\tnoun.plant\t1' in z.read('wordnet/lexnames').decode(),'file id')
        for line in z.read('wordnet/data.noun').decode().splitlines():
            if not line or not line[0].isdigit():continue
            pre,desc=line.split(' | ',1);f=pre.split()
            words=[v.replace('_',' ')for v in f[4:4+int(f[3],16)*2:2]]
            for v in words:lex[canon(v)].add(f[0])
            if f[1]!='20':continue
            matched=[v for v in words if v in src]
            if len(matched)==1:plant[matched[0]].append((f[0],words,desc.lower()))
    log('synsets',1,2)
    multi=r'\b(?:black|blue|brown|grey|gray|green|orange|pink|purple|red|white|yellow|violet|gold|golden|scarlet|cream|ivory|crimson|buff|lilac|lavender|rose|mauve|magenta|azure|russet|maroon|silvery|sulphur|indigo|salmon|carmine|coral|[a-z]+ish)\b'
    direct=r'(?<![\w-])('+'|'.join(inv.HUES+['grey'])+r')\s+(?:flowers?|blossoms?)\b'
    result=[];summary=Counter()
    for name,senses in sorted(plant.items()):
        x=src[name];c=x['code'];y=x['color'];sci=set(safe35(tok,name));old={canon(a[0])for a in json.loads(x['aliases'])}
        valid=({c}==allnames[canon(name)] and len(lex[canon(name)])==1 and len(senses)==1)
        for ref,lemmas,desc in senses:
            opts=[];hues=re.findall(multi,desc);matches=re.findall(direct,desc)
            simple=valid and len(matches)==len(hues)==1 and not re.search(r'\b(?:sometimes|usually|rarely|variegated|bicolored|pale|dark|light|striped|spotted|tinged|often|occasionally)\b',desc)
            label=inv.clean(matches[0])if simple else ''
            match='support'if label==y else 'discordant'if label else 'complex'if matches else 'noDirect'
            for word in sorted(set(lemmas)):
                k=canon(word)
                if not valid or len(lex[k])!=1 or k in old or k==canon(name)or allnames.get(k,set())-{c}:continue
                if re.fullmatch('[A-Z][a-z]+ [a-z-]+',word)or set(k.split())&set(canon(name).split()):continue
                seq=safe35(tok,word,True)
                if not seq or set(seq)&sci:continue
                opts.append([word,'lex',ref,x['unasked']=='True'and k not in seen,seq])
            summary[match]+=1;result.append(dict(code=c,taxon=name,family=x['family'],genus=x['genus'],reference=y,
                conservative=x['conservative'],out34=x['out34'],sense=ref,one=valid,direct=label,status=match,extra=json.dumps(opts,separators=(',',':'))))
    rows=[]
    for key in sorted(summary):
        rr=[v for v in result if v['status']==key]
        rows.append(dict(status=key,senses=len(rr),species=len({v['code']for v in rr}),genera=len({v['genus']for v in rr}),
            agreementOutside34=sum(v['out34']=='True' and key=='support'for v in rr),aliasCandidates=sum(len(json.loads(v['extra']))for v in rr)))
    log('join',2,2)
    return dict(sha=WNZIP,license=WNLIC,base=len(src),synsets=len(result),counts=dict(summary),
        limit='Only prior P4535 candidate species. Dictionary statements are possible lexical evidence, not independent biological observations. Jurisdiction of common-name uniqueness is the local catalogs. No quotations used.'),result,rows
if __name__=='__main__':
    stage36(W36,lex36,dict(rule=SPEC36['supply'],sha=WNZIP,license=WNLIC),[],['p4535_aliases.py','p4535_sources.py','p4464_material.py'])
