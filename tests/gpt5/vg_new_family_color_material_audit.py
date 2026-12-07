import sys,json,gzip,csv,hashlib
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,'tests/gpt5')
from within_class_colour import taxonomy, OUT, SOURCE, COLORS, normalized
from named_photo_colour import VAW
ROOT=Path('.').resolve(); Q=SOURCE/'questions.jsonl'
idx,syn,canonical,tag=taxonomy()
seen={q['family_id'] for q in map(json.loads,Q.open(encoding='utf-8')) if q.get('source')=='VG'}
held_ids=set()
for split in ('val','test'):
 p=VAW/(split+'.json')
 if p.exists():
  held_ids.update(int(x['image_id']) for x in json.load(p.open(encoding='utf-8')))
# Each image contributes equal mass; per-image instances share mass equally.
inst=defaultdict(lambda:defaultdict(list))
with gzip.open(SOURCE/'photo-instances.tsv.gz','rt',encoding='utf8',newline='') as f:
 for r in csv.DictReader(f,delimiter='\t'):
  ss=r['synsets']
  if not ss or '|' in ss or int(r['image_id']) in held_ids: continue
  iid=int(r['image_id']); isheld=int(hashlib.blake2s(str(iid).encode()).hexdigest()[:8],16)%5==0
  labs=[c for c in r['basic_colors'].split('|') if c in COLORS]
  if labs: inst[ss][iid].append((isheld,labs))
ans=[]; stage=Counter()
for ss,byimg in inst.items():
 off=idx.get(ss)
 stage['all']+=1
 if not off: stage['no_wordnet']+=1; continue
 if ss in seen: stage['seen']+=1; continue
 names,parents,gloss,instance=syn[off]
 if len(parents)!=1 or instance: continue
 sets={False:[],True:[]};counts={False:Counter(),True:Counter()}
 for iid,records in byimg.items():
  h=records[0][0]
  # ensure image-level label proportions: average instance vectors, then image.
  mass=Counter()
  for _,labs in records:
   for c in set(labs): mass[c]+=1/max(1,len(set(labs)))
  size=sum(mass.values())
  if not size: continue
  for c,v in mass.items(): counts[h][c]+=v/size
  sets[h].append(iid)
 def stat(h):
  n=len(sets[h]); p={c:counts[h][c]/n for c in COLORS} if n else {}
  order=sorted(p,key=lambda c:-p[c]);return (n,order[0],p[order[0]],p[order[0]]-p[order[1]]) if n and len(order)>1 else (n,None,0,0)
 a,b=stat(False),stat(True)
 stage['parent_ok']+=1
 if a[0]<8 or b[0]<8: stage['n']+=1; continue
 if a[1]!=b[1]: stage['same_mode']+=1; continue
 if a[2]<.65 or b[2]<.65: stage['share']+=1; continue
 if a[3]<.20 or b[3]<.20: stage['lead']+=1; continue
 # Need obvious concrete referent; retain gloss for an audit instead of auto-deciding concreteness.
 ans.append(dict(synset=ss,lemma=names[0].replace('_',' '),aliases=[x.replace('_',' ') for x in names],parent=canonical.get(parents[0]),gloss=gloss,color=a[1],train_images=a[0],held_images=b[0],train_share=round(a[2],3),held_share=round(b[2],3),train_lead=round(a[3],3),held_lead=round(b[3],3)))
ans.sort(key=lambda x:(x['color'],x['lemma']))
out=Path('tests/gpt5/result/vg_new_family_color_prediction_v1/material-candidate-audit.json')
out.write_text(json.dumps(dict(method='image-balanced stable photo colour prevalence; no model execution',source='Visual Genome photo-instances; image-id BLAKE2s 80/20; VAW val/test image IDs excluded',existing_model_senses_excluded=True,criteria=dict(train_and_held_images_min=8,same_mode=True,mode_share_min=0.65,mode_lead_min=0.20,unique_ordinary_wordnet_parent=True),stage_counts=dict(stage),eligible_count=len(ans),by_colour=dict(Counter(x['color'] for x in ans)),model_forward_count=0,items=ans),ensure_ascii=False,indent=2),encoding='utf-8')
print('stages',stage);print('eligible',len(ans),'by color',dict(Counter(x['color'] for x in ans)))
for x in ans:print(x['color'],x['lemma'],'|',x['parent'],'|',x['train_images'],x['held_images'],'|',x['gloss'])
print('saved',out)


