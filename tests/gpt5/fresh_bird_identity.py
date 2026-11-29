"""Freeze fixed-part comparisons between unprompted bird species using real CUB observations."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import gzip,json,re,shutil,sys
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from bird_part_measure import META,dictionary,normalize,N,COLORS
from bird_part_material import OUT as SOURCE,read,save,file_sha,digest,checked_dir,write_lines,validate_plan
from within_class_colour import taxonomy, WN_SHA, OUT as WN
from deploy.test_archive_client import Client,runtime_identity

D=SOURCE.parent/'fresh_bird_identity_v1';ENTRY=ROOT/'tests/gpt5/fresh_bird_identity.py'
PARTS={'bill':['beak'],'wing':['left wing','right wing'],'leg':['left leg','right leg'],'eye':['left eye','right eye']}
RULE=dict(question='Can previously unprompted, identifiable bird species be distinguished from real photographs of one specified body part by colour? Use bill, wing, leg and eye: same anatomical character across names. Old seven feather-patch contrasts, spectra and colours already measured do not count as new model behaviours.',
    source='Verify CUB-200-2011 original author annotation hashes and USGS identity crosswalk. All 11,788 original photographs. Visible anatomical point (either side for paired parts). Accept probably or definitely present colour attributes, never score a missing attribute as black. Exclude observations with positive unsupported colours (buff, iridescent etc.) from basic-colour estimates; multiple supported colours split the one-photo weight. Preserve full positive, raw confidence and visibility, raw package identity and image ID.',
    fresh='Exclude earlier ambiguous scientific matching, duplicated taxon, transparent hue or compound cue, measured common name, taxon or synonym. Collect synonyms of the two historical general-name runs with WordNet. Match all retained local Qwen routine runs that have actual model output and input text. Only input exposure, not a species existing in an external observation database, disqualifies it as a new model question. Flag opaque alias coverage; no pretraining novelty claim.',
    stable='Per species and part, need at least eight eligible distinct photos in EACH original split. Derive mode on train, require at least .65 and runner-up lead at least .20 on train; same mode, >=.65 and lead >=.20 on test. Never pool splits to pass. Report metrics, unused observations, exceptions and source names for all 200 species. Original photo splits are for reference stability only.',
    stages='Cluster all sibling species by union of exact USGS genus OR final English bird-group word. Stable hash assigns whole clusters to discover/confirm, even for species not selected: mod 5 <3 goes to discovery. Use up to one congeneric pair per cluster, same fixed body part, different supported colours, no reused identity (prefer stronger weakest of 4 source cell proportions; ties by ID). Report same-colour species in a different cluster and macro units, including zero cells. Fix one primary part by discovery: most clusters with congeneric contrasts, then most distinct cluster/colour observations excluding the commonest colour, then most clusters, then bill, wing, leg, eye. Freeze before Qwen. For Qwen forecast, origin colours are separate from actual model answers.',
    gates='If >=8 held-independent contrast clusters in EACH stage, formal pair behaviour possible. If smaller, restrict to descriptive natural behaviour, provided discovery primary part has >=8 clusters, >=2 colours with >=2 clusters each. Measure all eligible primary discovery species even when same-genus pair power is low; keep other stage sealed. New semantic causal claim would separately require independent prediction, both wordings, controls, intervention and native restoration. One shared term like hawk can group multiple genera. Variability across photographed birds, lighting, sex and season remains.')
WHY='新增四个未作单部位辨名测试的解剖区域，将历史已测物名及词义别名排除，逐图核对能供无答案提示模型区分的同属异色对、异类同色对和独立家族容量。'

def register(token):
    checked_dir(D,600*2**20,operation='冻结新物名四个固定部位');h=read(D/'history.json');assert h['hits'][0]['total']==h['hits'][1]['total']==0
    parent=h['parents']['bird']
    for name in ('birds.json','annotation-hashes.json','identity-audit.json','source-annotations.zip'):assert file_sha(SOURCE/name)==parent['files'][name]
    files={}
    for w in sorted((SOURCE.parent/'routine-work').iterdir()):
        if not all((w/n).is_file() for n in ('questions.jsonl','case_results.jsonl','protocol.json','server-receipt.json')):continue
        p=read(w/'protocol.json')
        if 'qwen' not in str(p['acquisition']['model_id']).lower():continue
        ack=read(w/'server-receipt.json');hs={a['name']:a['sha256'] for a in ack['artifacts']}
        assert all(hs[n]==file_sha(w/n) for n in ('questions.jsonl','case_results.jsonl'))
        files[w.name]=dict(run=ack['run_id'],q=hs['questions.jsonl'],a=hs['case_results.jsonl'])
    assert {'run-8gjenu06','run-atdtix1h'}<=files.keys() and file_sha(WN/'wordnet.zip')==WN_SHA
    save(D/'exposure-files.json',files)
    qp=D/'questions.jsonl';write_lines(qp,[dict(case_id=str(i),parts=list(PARTS),unit='CUB photo') for i in range(1,N+1)])
    orig=read(SOURCE/'protocol.json');code=file_sha(ENTRY);qsha=file_sha(qp)
    cfg=RULE|dict(history=file_sha(D/'history.json'),old_files=file_sha(D/'exposure-files.json'),wordnet=WN_SHA,parts=PARTS,source=parent['receipt'],readers={n:file_sha(ENTRY.with_name(n)) for n in ['within_class_colour.py','bird_part_measure.py']})
    p=orig|dict(title='未测鸟名能否区分同部位颜色：鸟喙、翼、足和眼的照片证据',objective=RULE['question'],alternatives=RULE['fresh'],principle=RULE['stable'],hypothesis=RULE['gates'],criteria=RULE['gates'],entrypoint_sha256=code,
        dataset=orig['dataset']|dict(id='CUB-200-2011-fixed-part-fresh-species',content_sha256=qsha,questions_file_sha256=qsha,exposure='Archived real observations; four new fixed-part measurements. No new model answers.'),
        acquisition=orig['acquisition']|dict(code_sha256=code,environment_sha256=digest(runtime_identity()),inputs_sha256=digest([parent['files']['source-annotations.zip'],qsha]),capture=dict(readouts=list(PARTS),layers=['source annotation'],boundary='per photo, per original attribute including confidence and pair of visible keypoints')),
        analysis=dict(method_version='cub-fresh-name-fixed-part.v1',code_sha256=code,scoring_sha256=digest(RULE),selection=cfg,required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);cl=Client(token_file=token);fp=cl.preflight(p);save(D/'protocol.json',p);save(D/'preflight.json',fp)
    reg=cl.start(fp,'bird-fixed-identity-'+digest(p)[:18],'new_acquisition',WHY,parent['run']);save(D/'registration.json',reg);print(reg['id'],len(files),flush=True)

def name_exposure(birds):
    files=read(D/'exposure-files.json');idx,syn,_,_=taxonomy()
    old=set();aliases=set();measured_inputs=set()
    for folder,m in files.items():
        w=SOURCE.parent/'routine-work'/folder
        assert file_sha(w/'questions.jsonl')==m['q'] and file_sha(w/'case_results.jsonl')==m['a']
        with (w/'case_results.jsonl').open(encoding='utf8') as f:
            ids={r['case_id'] for line in f for r in [json.loads(line)] if isinstance(r.get('output'),str) or isinstance(r.get('generated_ids'),list) and r['generated_ids']}
        with (w/'questions.jsonl').open(encoding='utf8') as f:
            for line in f:
                q=json.loads(line)
                if q['case_id'] not in ids:continue
                if q.get('prompt'):measured_inputs.add(' '+' '.join(re.findall('[a-z]+',q['prompt'].lower()))+' ')
                if folder in ('run-8gjenu06','run-atdtix1h'):
                    old.add(q['noun'].strip().casefold());sid=q.get('family_id','')
                    if sid in idx:aliases.update(normalize(a) for a in syn[idx[sid]][0])
    oldnames={normalize(n) for n in old};extra=read(SOURCE/'identity-audit.json')['extra']
    for b in birds:
        bad=list(b['reasons'])+list(extra.get(str(b['id']),[]))
        terms={t for t in [b['name'],b['taxon']] if t}
        for target in list(terms):
            prefix=target.lower().replace(' ','_')+'.n.'
            for k in (k for k in idx if k.startswith(prefix)):
                # Restrict alternate-name expansion to actual bird senses.
                off=idx[k];front=[off];visited=set()
                while front:
                    off1=front.pop()
                    if off1 in visited:continue
                    visited.add(off1);front+=syn[off1][1]
                if idx.get('bird.n.01') in visited:terms.update(n.replace('_',' ') for n in syn[off][0])
        for t in sorted(terms):
            form=normalize(t);text=' '+' '.join(re.findall('[a-z]+',t.lower()))+' '
            if form in oldnames or form in aliases:bad.append('previous name/synonym: '+t)
            elif any(text in prompt for prompt in measured_inputs):bad.append('name in a retained previous prompt: '+t)
        b['aliases']=sorted(terms);b['excluded']=sorted(set(bad))
    assert len(old)==1421,len(old)
    return dict(original_names=len(old),synonyms=len(aliases),model_runs=len(files),distinct_prompt_strings=len(measured_inputs))

def cluster(birds):
    parent={b['id']:b['id'] for b in birds if not b['excluded']}
    def key(i):
        while parent[i]!=i:i=parent[i]
        return i
    members=defaultdict(list)
    for b in birds:
        if b['id'] in parent:
            for t in ('g:'+b['genus'],'w:'+b['name'].lower().split()[-1]):members[t].append(b['id'])
    for ids in members.values():
        for i in ids[1:]:
            a,b=key(i),key(ids[0]);parent[max(a,b)]=min(a,b)
    for b in birds:
        b['cluster']=key(b['id']) if b['id'] in parent else None
        b['stage']=('discovery' if int(digest(['bird-fixed-v1',b['cluster']])[:8],16)%5<3 else 'confirm') if b['cluster'] is not None else None

def raw():
    for n,h in read(SOURCE/'annotation-hashes.json').items():assert file_sha(META/n)==h
    assert file_sha(META/'usgs-bbl.html')==read(SOURCE/'taxonomy-source.json')['sha']
    at=dictionary('attributes.txt');parts=dictionary('parts/parts.txt')
    pnames=list(PARTS);colorcodes=sorted({v.split('::')[1] for v in at.values() if any(v.startswith('has_'+k+'_color::') for k in PARTS)})
    attrs={i:(j,colorcodes.index(v.split('::')[1])) for i,v in at.items() for j,k in enumerate(PARTS) if v.startswith('has_'+k+'_color::')}
    assert all(sum(j==p for j,_ in attrs.values())>=11 for p in range(4))
    loc=np.zeros((N+1,15),bool);seen=np.zeros_like(loc)
    for s in (META/'parts/part_locs.txt').read_text().splitlines():
        i,k,_,_,v=s.split();i=int(i);k=int(k)-1;assert not seen[i,k];seen[i,k]=True;loc[i,k]=int(v)==1
    assert seen[1:].all()
    vis=np.stack([loc[:,[i-1 for i,v in parts.items() if v in names]].any(1) for names in PARTS.values()],1)
    cert=np.zeros((N+1,4,len(colorcodes)),np.int8);checked=np.zeros((N+1,len(at)),bool)
    with (META/'attributes/image_attribute_labels.txt').open('rb') as f:
        for line in f:
            if not line.strip():continue
            i,k,yes,c=map(int,line.split()[:4]);assert not checked[i,k-1] and yes in (0,1) and 1<=c<=4;checked[i,k-1]=True
            if k in attrs:
                j,l=attrs[k];cert[i,j,l]=c if yes else -c
    assert checked[1:].all()
    plus=cert>=3
    mapped=[COLORS.index('gray' if c=='grey' else c) if ('gray' if c=='grey' else c) in COLORS else -1 for c in colorcodes]
    pos=np.zeros((N+1,4,len(COLORS)),bool)
    for k,c in enumerate(mapped):
        if c>=0:pos[:,:,c]|=plus[:,:,k]
    ok=vis&~plus[:,:,np.array(mapped)<0].any(2)&pos.any(2)
    wt=pos/np.maximum(pos.sum(2),1)[:,:,None]*ok[:,:,None]
    ids,splits=[np.array([0]+[int(v) for _,v in sorted(dictionary(f).items())]) for f in ['image_class_labels.txt','train_test_split.txt']]
    np.savez_compressed(D/'observations.npz',visible=vis[1:],confidence=cert[1:],attr_ids=[(i,*jk) for i,jk in attrs.items()],colors=colorcodes,weight=wt[1:].astype('float32'),species_id=ids[1:],train=splits[1:])
    return wt,ids,splits

def measure():
    p=read(D/'protocol.json');assert file_sha(ENTRY)==p['entrypoint_sha256'] and read(D/'registration.json')['state']=='running'
    assert file_sha(D/'exposure-files.json')==p['analysis']['selection']['old_files'] and file_sha(WN/'wordnet.zip')==WN_SHA
    birds=read(SOURCE/'birds.json');expose=name_exposure(birds);cluster(birds);wt,sids,split=raw()
    for b in birds:
        b['parts']={}
        for j,part in enumerate(PARTS):
            cell={};eligible=True;prev=None
            for tr,title in [(1,'train'),(0,'test')]:
                indexes=np.flatnonzero((sids==b['id'])&(split==tr));weights=wt[indexes,j];count=int(np.rint(weights.sum()));dist=weights.sum(0)/max(count,1)
                order=np.argsort(-dist,kind='stable');top=int(order[0]);mass=float(dist[top]);lead=float(mass-dist[order[1]]);col=COLORS[top] if count else None
                eligible=eligible and count>=8 and mass>=.65 and lead>=.20 and (tr==1 or prev==col);prev=col
                cell[title]=dict(photos=count,mode=col,share=mass,lead=lead,distribution=dist.tolist(),example=[int(i) for i in indexes if wt[i,j,top]>0][:4],counter=[int(i) for i in indexes if wt[i,j].sum()>0 and wt[i,j,top]==0][:4])
            b['parts'][part]=dict(stable=eligible,color=cell['train']['mode'],**cell)
    panels={}
    for name in PARTS:
        panels[name]={}
        for stage in ('discovery','confirm'):
            valid=[b for b in birds if b['stage']==stage and b['parts'][name]['stable']];counts=defaultdict(set);pairs=defaultdict(list)
            for b in valid:counts[b['parts'][name]['color']].add(b['cluster'])
            for a,b in combinations(valid,2):
                if a['genus']==b['genus'] and a['parts'][name]['color']!=b['parts'][name]['color']:
                    strength=min(v['parts'][name][split]['share'] for v in (a,b) for split in ['train','test'])
                    pairs[a['cluster']].append((-strength,a['id'],b['id']))
            examples=[list(min(ls)[1:]) for k,ls in sorted(pairs.items())];ncol={k:len(v) for k,v in counts.items()}
            panels[name][stage]=dict(species=[b['id'] for b in valid],clusters=len({b['cluster'] for b in valid}),genera=len({b['genus'] for b in valid}),by_colour=ncol,pairs=examples,possible_pairs=sum(map(len,pairs.values())),
                cross_group_same_colour=sum(a['cluster']!=b['cluster'] and a['parts'][name]['color']==b['parts'][name]['color'] for a,b in combinations(valid,2)))
    def priority(k):
        d=panels[k]['discovery'];counts=list(d['by_colour'].values());return len(d['pairs']),sum(counts)-max(counts,default=0),d['clusters'],-list(PARTS).index(k)
    chosen=max(PARTS,key=priority);d=panels[chosen]['discovery']
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],sources=read(D/'history.json')['parents']['bird']['run'],parts=panels,selected=chosen,exposure=expose,eligible_names=sum(not b['excluded'] for b in birds),n_photos=N,
        pair_capacity=all(len(v['pairs'])>=8 for v in panels[chosen].values()),descriptive_capacity=d['clusters']>=8 and sum(v>=2 for v in d['by_colour'].values())>=2))
    write_lines(D/'species.jsonl',birds)
    with gzip.open(D/'case_results.jsonl.gz','wt',encoding='utf8') as f:
        for i in range(1,N+1):
            f.write(json.dumps(dict(case_id=str(i),species=int(sids[i]),train=int(split[i]),weights=wt[i].tolist()),separators=(',',':'))+'\n')
    print(chosen,expose,[(k,[(len(v['species']),v['clusters'],len(v['pairs'])) for v in pair.values()]) for k,pair in panels.items()],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    else:measure()
