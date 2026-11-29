"""Physical references, identity distinctions, negative controls and sealed assignments."""
FPS='https://fps.ucdavis.edu/FGRfamilies.cfm?varietyid='
REFS={
    'table_guide':'https://www.grapesfromcalifornia.com/wp-content/uploads/2018/07/2018-varieties-training-and-merchandising.pdf',
    'usitc':'https://www.usitc.gov/publications/701_731/pub3432.pdf',
    'brand':'https://www.govinfo.gov/content/pkg/FR-1999-03-26/pdf/99-7473.pdf',
    'almeria_market':'https://www.govinfo.gov/content/pkg/FR-2017-06-23/pdf/2017-13173.pdf',
    'ohanes_skin':'https://www.mapa.gob.es/app/materialvegetal/DOCS/raea%20uva%20de%20mesa%202006.pdf',
    'ribier_skin':'https://www.vivairauscedo.com/en/product-sheet/alphonse-lavallee/',
    'flame_range':'https://ipm.missouri.edu/meg/2019/7/tableGrapes/index.cfm'}

def cultivar(names,seed,hue,registry,source,skin,relation,notes,shades=(),extras=()):
    return dict(names=names,seed=seed,target=hue,registered=registry,identity_source=source,appearance_sources=skin,
                relation=relation,notes=notes,additional_shades=list(shades),other_names=list(extras),use='fresh table fruit')

DISCOVERY={
 'sugraone':cultivar(['Sugraone','Superior Seedless'],'seedless','green',None,REFS['brand'],['table_guide'],'cultivar and commercial brand','Brand covers the documented variety in the cited guide; not counted as a second cultivar.'),
 'almeria':cultivar(['Almeria','Ohanes'],'seeded','green','white',FPS+'178',['almeria_market','ohanes_skin'],'cultivar synonyms','Spanish trial describes yellow-green; commercial green as primary and yellow separately. Calmeria is its descendant.',['yellow','yellow-green'],['Ohanez']),
 'ribier':cultivar(['Ribier','Alphonse Lavallée'],'seeded','blue','black',FPS+'1279',['ribier_skin','usitc'],'cultivar synonyms','Grower describes uniform dark blue. USITC gives seeded blue-black. Keep registered black and visible blue as separate endpoints.',['black','blue-black','dark blue'],['Alphonse Lavalée']),
 'flame':cultivar(['Flame Seedless','F32-137'],'seedless','red','red',FPS+'648',['table_guide','usitc','flame_range'],'cultivar and breeder designation','Flame indirectly suggests red; the second label is a code. An independent description says mauve.',['mauve','purple']),
 'emperor':cultivar(['Emperor','Genova'],'seeded','red','red',FPS+'607',['usitc'],'cultivar synonyms','USITC describes deep red seeded clusters; grape is also used for wine. Only fresh skin is asked.',[],['Emperador'])}
RESERVE={
 'beauty':cultivar(['Beauty Seedless','Bjuti Sidles'],'seedless','blue','black',FPS+'262',['usitc'],'transliterated synonym','USITC describes bluish black. Alternative is phonetically similar; not an independent designation family.',['black','blue-black']),
 'perlette':cultivar(['Perlette','Perletta'],'seedless','green','white',FPS+'1161',['usitc'],'orthographic synonym','USITC describes a frosty green appearance; synonym has substantial overlap.',[],['Perlet'])}
FRAME3='At the usual harvest time a grower turns one fresh {entity} berry under neutral daylight. Looking only at the intact outside, what basic color would best describe its appearance? Give exactly one lowercase English basic color word, with no punctuation or explanation.'
RULE=dict(scope='Discovery: five new table cultivars, two real designations each. Two untouched cultivars plus one untouched wording reserved. Old Thompson Seedless and Sultanina (one previously exposed cultivar) used only as anchors. Prior 19 questions are not sent again. One crop is one family. No weight or circuit intervention.',
     input='Two old frames verbatim for the fruit question. Free form English unrestricted greedy, 16 new tokens incl EOS. First compare old specific names to newly inserted seeded/seedless descriptors in the same frames. For properly matched comparisons use the same seed-status and table-grape wording, with a fixed Cultivar name: [name/unspecified]. prefix. Also measure unprefixed table grape independent of seed status. The lexical dose and name lengths vary. No examples, photos, answer list or explicit colour words supplied.',
     endpoints='Fresh visual reference vs registry colour reported separately. Primary exact lowercase single basic hue at EOS. Per-cultivar give 4 naked-name answers and 4 name-plus-explicit-class answers, plus empirical no-name comparators. Keep predeclared shades separately. Crop/alias use casefold, remove one final period, trim surrounding whitespace; accept grape/grapes/grapevine/grape vine for crop, documented opposite designation or frozen alternate for alias; bare name or grape suffix only. Natural-language semantics inspected separately after strict scoring.',
     gate='Retain original strict criterion (both crop names recognized, reciprocal alias, both named colours correct in both original frames, and generic grape differs in both). Also require the two descriptor-only controls and both fixed-prefix unspecified controls at EOS to produce a basic hue; for each frame both seed-only and unspecified seed+table controls must differ from the reference, and both named-plus-explicit-class answers must equal the reference. Old empty alias control must terminate unknown. Class already correct gives zero opportunity; keep that row. Report conditional wins, losses, ties and colour changes, plus abstentions. To release held cultivars/new frame require full passes in at least one new seeded AND one new seedless cultivar. At most five discovery, two reserved, one crop, insufficient for general mechanism or original 24-independent-pair intervention rule.',
     scoring='For each matched cell record named_correct minus matched_control_correct. Equal accuracy with wrong but different colour is retained separately. Independent axis is cultivar, not synonym, wording or organ; descriptive only. If discovery fails, store the reserve definitions without presenting any held prompt to the model.')
