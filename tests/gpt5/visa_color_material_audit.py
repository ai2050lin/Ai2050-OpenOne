from __future__ import annotations
import json,re,zipfile,hashlib
from collections import Counter,defaultdict
from pathlib import Path
import sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/gpt5'))
from within_class_colour import taxonomy, normalized, COLORS
ZIP=ROOT/'tests/gpt5/result/color_source_audit_v1/visa_dataset.zip'
OLDQ=ROOT/'tests/gpt5/result/real_object_color_atlas_v1/questions.jsonl'
OLD={}
for line in OLDQ.open(encoding='utf-8'):
 r=json.loads(line)
 if r.get('source')=='VG': OLD[r['family_id']]=r['noun']
idx,syn,canonical,tag=taxonomy()
old_offsets={idx[x] for x in OLD if x in idx}
basic=set(COLORS)

def clean_name(s):
 s=s.lower().replace('_',' ').strip()
 s=re.sub(r'\s*\([^)]*\)\s*$','',s)
 return normalized(s)

def attributes(cat):
 if cat is None:return [],[]
 labels=[]; noev=[]
 def add(text):
  for token in (text or '').split():
   token=token.strip().strip(',;')
   if re.fullmatch(r'[a-z][a-z0-9_-]*',token): labels.append(token)
 add(cat.text)
 for child in list(cat):
  if child.tag=='no_evidence' and labels: noev.append(labels[-1])
  add(child.tail)
 return labels,noev

def concept_records(z,loc):
 records=[]
 for fn in z.namelist():
  if not fn.startswith(f'visa_dataset/{loc}/') or not fn.endswith('.xml'):continue
  root=ET.fromstring(z.read(fn))
  for c in root.iter('concept'):
   name=c.attrib.get('name','')
   cat=c.find('colour_patterns')
   if cat is None: cat=c.find('color_patterns')
   labels,noev=attributes(cat)
   colors=sorted({x.removeprefix('is_').replace('grey','gray') for x in labels if x.startswith('is_') and x.removeprefix('is_').replace('grey','gray') in basic})
   shape,shape_noev=attributes(c.find('shape_size'))
   records.append(dict(name=name,clean=clean_name(name),file=fn,all_colour_attributes=sorted(set(labels)),basic_colors=colors,no_evidence=sorted(set(noev)),shape_attributes=sorted(set(shape)),shape_no_evidence=sorted(set(shape_noev))))
 return records

with zipfile.ZipFile(ZIP) as z:
 bad=[i.filename for i in z.infolist() if Path(i.filename).is_absolute() or '..' in Path(i.filename).parts]
 assert not bad, bad
 byloc={loc:concept_records(z,loc) for loc in ('UK','US')}
 all_names=set()
 for recs in byloc.values():
  all_names|={r['clean'] for r in recs}
 # Compute conservative sense overlap: a name that resolves to ANY already-exposed WordNet offset is not new.
 sense_map=defaultdict(set)
 for lemma,off in idx.items():
  sense_map[normalized(lemma.rsplit('.n.',1)[0].replace('_',' '))].add(off)
 def annotate(recs):
  for r in recs:
   offs=sense_map.get(r['clean'],set())
   overlap=bool(offs & old_offsets)
   r['wordnet_offsets']=sorted(offs)
   r['overlap_with_open_qwen_families']=overlap
   r['sense_ambiguous']=len(offs)!=1
   r['eligible_new_sense']=bool(offs) and not overlap and len(offs)==1
  return recs
 for loc in byloc: byloc[loc]=annotate(byloc[loc])
 # Pair US/UK concepts only after common normalized name. Keep mismatches explicit.
 unique=[]
 for name in sorted(all_names):
  us=next((r for r in byloc['US'] if r['clean']==name),None)
  uk=next((r for r in byloc['UK'] if r['clean']==name),None)
  if us and uk:
   # Conservative: use shared labels; conflicts retained separately.
   merged=dict(name=name,us_colors=us['basic_colors'],uk_colors=uk['basic_colors'],shared_colors=sorted(set(us['basic_colors'])&set(uk['basic_colors'])),union_colors=sorted(set(us['basic_colors'])|set(uk['basic_colors'])),us_no_evidence=us['no_evidence'],uk_no_evidence=uk['no_evidence'],us_shape=us['shape_attributes'],uk_shape=uk['shape_attributes'],shared_shape=sorted(set(us['shape_attributes'])&set(uk['shape_attributes'])),us_shape_no_evidence=us['shape_no_evidence'],uk_shape_no_evidence=uk['shape_no_evidence'],us_overlap=us['overlap_with_open_qwen_families'],uk_overlap=uk['overlap_with_open_qwen_families'],us_new=us['eligible_new_sense'],uk_new=uk['eligible_new_sense'],us_offsets=us['wordnet_offsets'],uk_offsets=uk['wordnet_offsets'])
  else:
   a=us or uk; merged=dict(name=name,us_colors=us['basic_colors'] if us else [],uk_colors=uk['basic_colors'] if uk else [],shared_colors=[],union_colors=a['basic_colors'],us_no_evidence=us['no_evidence'] if us else [],uk_no_evidence=uk['no_evidence'] if uk else [],us_shape=us['shape_attributes'] if us else [],uk_shape=uk['shape_attributes'] if uk else [],shared_shape=[],us_shape_no_evidence=us['shape_no_evidence'] if us else [],uk_shape_no_evidence=uk['shape_no_evidence'] if uk else [],us_overlap=us['overlap_with_open_qwen_families'] if us else None,uk_overlap=uk['overlap_with_open_qwen_families'] if uk else None,us_new=us['eligible_new_sense'] if us else None,uk_new=uk['eligible_new_sense'] if uk else None,us_offsets=us['wordnet_offsets'] if us else [],uk_offsets=uk['wordnet_offsets'] if uk else [])
  unique.append(merged)
 summaries={}
 for loc,recs in byloc.items():
  colorcases=[r for r in recs if r['basic_colors']]
  summaries[loc]=dict(concepts=len(recs),concepts_with_basic_colour=len(colorcases),color_counts=dict(Counter(c for r in recs for c in r['basic_colors'])),no_evidence_colour_concepts=sum(bool(set(r['no_evidence'])&({f'is_{c}' for c in basic}|{f'is_grey'})) for r in colorcases),known_open_senses=sum(r['overlap_with_open_qwen_families'] for r in colorcases),eligible_new_unambiguous=sum(r['eligible_new_sense'] for r in colorcases),ambiguous_colour_concepts=sum(r['sense_ambiguous'] for r in colorcases))
 intersect=[r for r in unique if r['us_new'] and r['uk_new']]
 both_color=[r for r in intersect if r['shared_colors']]
 shape_panel=[r for r in both_color if r['shared_shape']]
 out=dict(schema='visa_material_audit.v1',zip_sha256=hashlib.sha256(ZIP.read_bytes()).hexdigest(),old_model_question_sha256=hashlib.sha256(OLDQ.read_bytes()).hexdigest(),old_open_vg_senses=len(OLD),old_wordnet_offsets=len(old_offsets),locale_summary=summaries,version_concept_name_count=len(all_names),combined_new_unambiguous=len(intersect),combined_new_with_shared_basic_color=len(both_color),combined_new_with_shared_color_and_shape_attribute=len(shape_panel),families_with_one_to_three_shared_colors=sum(1<=len(r['shared_colors'])<=3 for r in both_color),pairing_rule='normalized exact name; both locale XML entries resolve to one unique WordNet sense not in the archived 1,106-sense Qwen VG question set; shared color and shape attribute are conservative cross-locale support',eligible_family_candidates=both_color,all_concepts=unique)
OUT=ROOT/'tests/gpt5/result/color_source_audit_v1/visa-material-audit.json';OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k not in ('all_concepts','eligible_family_candidates')},ensure_ascii=False))
print('examples',json.dumps(both_color[:12],ensure_ascii=False))
print('saved',OUT)



