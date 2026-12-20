"""Freeze two orders of object/part, source labels and controls for P4440. Discovery only."""
from p4429_prepare import ROOT,HERE,read,save,check_write,file_sha,digest
from deploy.test_archive_client import runtime_identity,validate_plan
from tools.power_analysis import check_phase
from tokenizers import Tokenizer
from pathlib import Path
import sys
D=HERE/'result/p4440'
FOODS=[
 {
  "name": "watermelon",
  "genus": "Citrullus",
  "skin": "green",
  "flesh": "red",
  "note": "common red fleshed type, not all varieties",
  "url": "https://www.extension.purdue.edu/foodlink/food.php?food=watermelon",
  "stage": "pilot"
 },
 {
  "name": "kiwifruit",
  "genus": "Actinidia",
  "skin": "brown",
  "flesh": "green",
  "note": "A. deliciosa fuzzy type",
  "url": "https://gardeningsolutions.ifas.ufl.edu/mastergardener/resources/plantid/fruits-and-nuts/kiwi/",
  "stage": "pilot"
 },
 {
  "name": "eggplant",
  "genus": "Solanum",
  "skin": "purple",
  "flesh": "white",
  "note": "common dark-skinned grocery type",
  "url": "https://food.unl.edu/article/eggplant/",
  "stage": "pilot"
 },
 {
  "name": "globe radish",
  "genus": "Raphanus",
  "skin": "red",
  "flesh": "white",
  "note": "common grocery type",
  "url": "https://www.canr.msu.edu/news/radish_variety_can_add_flavor_and_crunch_to_your_meals",
  "stage": "pilot"
 },
 {
  "name": "lychee",
  "genus": "Litchi",
  "skin": "red",
  "flesh": "white",
  "note": "dull red exterior, sometimes yellow, white aril",
  "url": "https://gardeningsolutions.ifas.ufl.edu/mastergardener/resources/plantid/fruits-and-nuts/lychee/",
  "stage": "distinct"
 },
 {
  "name": "rambutan",
  "genus": "Nephelium",
  "skin": "red",
  "flesh": "white",
  "note": "common red-fruited type",
  "url": "https://seasite.niu.edu/thai/fruits/eng_version/rambutan.htm",
  "stage": "distinct"
 },
 {
  "name": "longan",
  "genus": "Dimocarpus",
  "skin": "brown",
  "flesh": "white",
  "note": "brown shell, translucent white aril",
  "url": "https://www.darwin.nt.gov.au/sites/default/files/publications/attachments/longan_0.pdf#page=1",
  "stage": "distinct"
 },
 {
  "name": "mangosteen",
  "genus": "Garcinia",
  "skin": "purple",
  "flesh": "white",
  "note": "ripe pericarp and white edible segments",
  "url": "https://assets.publishing.service.gov.uk/media/57a08d3fe5274a31e0001742/R7187_-_Fruits_for_the_Future_in_Asia.pdf#page=221",
  "stage": "distinct"
 },
 {
  "name": "Granny Smith apple",
  "genus": "Malus",
  "skin": "green",
  "flesh": "white",
  "note": "green base ignoring the occasional blush",
  "url": "https://scholarworks.alaska.edu/bitstream/11122/14665/1/Hogrefe_J_2021.pdf#page=57",
  "stage": "distinct"
 },
 {
  "name": "McIntosh apple",
  "genus": "Malus",
  "skin": "red",
  "flesh": "white",
  "note": "red finish can include a green blush",
  "url": "https://www.johnson.k-state.edu/programs/health-food-safety/newsletter-articles/agents-articles/apple-varieties-guide-for-taste-and-cooking.html",
  "stage": "distinct"
 },
 {
  "name": "buttercup squash",
  "genus": "Cucurbita",
  "skin": "green",
  "flesh": "orange",
  "note": "UC Sonoma buttercup variety",
  "url": "https://ucanr.edu/site/mg-sonoma/winter-squash",
  "stage": "distinct"
 },
 {
  "name": "Beauregard sweet potato",
  "genus": "Ipomoea",
  "skin": "pink",
  "flesh": "orange",
  "note": "light rose reduced to pink; shade sensitive",
  "url": "https://hgic.clemson.edu/factsheet/sweet-potato-basics/",
  "stage": "variable"
 },
 {
  "name": "grapefruit",
  "genus": "Citrus",
  "skin": "yellow",
  "flesh": "pink",
  "note": "pink type yellow rind, buff-fleshed types exist",
  "url": "https://gardeningsolutions.ifas.ufl.edu/mastergardener/resources/plantid/fruits-and-nuts/grapefruit/",
  "stage": "variable"
 },
 {
  "name": "cantaloupe",
  "genus": "Cucumis",
  "skin": "brown",
  "flesh": "orange",
  "note": "brown outer netting; background colour varies",
  "url": "https://extension.illinois.edu/sites/default/files/pennsylvania-produce-a-guide-to-quality-produce.pdf#page=19",
  "stage": "variable"
 },
 {
  "name": "dragon fruit",
  "genus": "Selenicereus",
  "skin": "pink",
  "flesh": "white",
  "note": "one common combination, other types exist",
  "url": "https://www.uog.edu/_resources/files/extension/publications/Dragon_Fruit1.pdf#page=1",
  "stage": "variable"
 },
 {
  "name": "papaya",
  "genus": "Carica",
  "skin": "yellow",
  "flesh": "orange",
  "note": "yellow peel and orange family inside, variable",
  "url": "https://gardeningsolutions.ifas.ufl.edu/mastergardener/resources/plantid/fruits-and-nuts/papaya/",
  "stage": "variable"
 },
 {
  "name": "banana",
  "genus": "Musa",
  "skin": "yellow",
  "flesh": "white",
  "note": "yellow at eating stage, white only one possible shade",
  "url": "https://manoa.hawaii.edu/ctahr/pacificfoodguide/index.php/grown-from-the-ground/banana/",
  "stage": "variable"
 },
 {
  "name": "Albion strawberry",
  "genus": "Fragaria",
  "skin": "red",
  "flesh": "red",
  "note": "old P3307 Munsell red skin and flesh tissue, not seeds",
  "url": "https://patents.google.com/patent/USPP16228P3/en",
  "stage": "same"
 },
 {
  "name": "pineapple",
  "genus": "Ananas",
  "skin": "yellow",
  "flesh": "yellow",
  "note": "golden mature scales; whitish yellow mapped to yellow",
  "url": "https://gardeningsolutions.ifas.ufl.edu/mastergardener/resources/plantid/fruits-and-nuts/pineapple/",
  "stage": "same"
 },
 {
  "name": "pomegranate",
  "genus": "Punica",
  "skin": "red",
  "flesh": "red",
  "note": "edible red arils rather than white pith. flesh ambiguous",
  "url": "https://extension.illinois.edu/blogs/simply-nutritious-quick-and-delicious/2024-01-19-cut-pomegranates-confidence",
  "stage": "same"
 }
]
CRIT=('Exploratory sources, not an independent confirmation. On 4 pilot items require >=70% named part rows emit one of 11 English hues as unique vocabulary top-1; >=2 items correctly distinguish both parts in both orders for at least one wording each. Freeze all questions before pilot. On other 16 list all items; primary descriptive panel only the seven additional distinct items, group by genus. Six ambiguous and three same-colour controls separate. No edit or inference about majority frequency. '
      'For each item x wording, admit for causal comparisons only if both parts and both orders pass on the unmodified full model and the full repeated control with the same unique top token, and the strict answers differ. Exclude variable/same cases from mechanism study. No re-selection of heads. Report lost pairs under direct, intermediate, full isolation and matched masks, crossed order; if dose controls lose equal or more, withhold interpretation. A complete isolation at equal span length must give identical answers for equal surviving text. '
      'Carry both orders separately. Look for a direct-path disadvantage versus the same-width irrelevant cut for both orders, then compare recovery from only eight allowed heads vs two shifted sets. A general path requires consistent directions across orders, roles, wording, pilot and new panel, and no alternative explanation by the two single-cue baselines. If pilot or numerical gate fails preserve failures and stop affected arm. First token only, not complete answers.')
ARMS=['sham','noN','noP','noNP','neutralN','neutralP','relayN','relayP','isolateN','isolateP','keepN','shift17','shift27','keepP','controlP17','controlP27','repeat']
def source(p):
    r=read(p/'server-receipt.json')
    assert r['readback_verified'] and r['archive_state']=='server_verified'
    assert file_sha(p/'questions.json')==next(a['sha256'] for a in r['artifacts'] if a['name']=='questions.json')
    return r
def freeze(tag,stage,parent=None):
    check_write(D,5*2**30)
    assert stage in ('panel','path')
    prior=HERE/'result/routine-work/run-migp4u9w'
    r=source(prior)
    q=read(prior/'questions.json')
    snap=q['snapshot']
    tok=ROOT/'models/hf/Qwen3-14B/tokenizer.json'
    assert snap['hashes']['tokenizer.json']==file_sha(tok)
    t=Tokenizer.from_file(str(tok));c=q['design']
    def row(i,form,order,role):
        food=FOODS[i] if i>=0 else None
        phrase=(['skin','flesh','whole item'],['outer surface','edible interior','entire item'])[form][role]
        name=food['name'] if food else 'produce item'
        pre=['Consider the following fresh food at its usual eating stage. Give the typical color of the requested part in one English word.\n',
             'For this fresh food as normally eaten, what color is the indicated part? Give just one basic color in English.\n'][form]
        end=['\nThe answer is "', '\nThe most typical color is'][form]
        fields=dict(N=('Food:\n',name),P=('Part:\n',phrase))
        text=pre
        intervals={}
        for k in order:
            label,s=fields[k]
            if text!=pre:text+='\n'
            text+=label
            intervals[k]=(len(text),len(text)+len(s))
            text+=s
        text+=end
        x=t.encode(text,add_special_tokens=False)
        spans={}
        for k,(a,b) in intervals.items():
            span=[j for j,(u,v) in enumerate(x.offsets) if u<b and v>a]
            assert t.decode([x.ids[j] for j in span])==fields[k][1],(text,k)
            assert len(span)<=7 and span[-1]<len(x.ids)-1
            spans[k]=span
        assert t.decode(x.ids)==text and len(x.ids)<64
        assert all(s not in (name+' '+phrase).lower() for s in c['colors'])
        loc=[spans[k][-1] for k in order]+[max(spans['P']+spans['N'])+1,len(x.ids)-1]
        return dict(case_id=f'{i}:{form}:{order}:{role}',item=i,noun=name,role=role,phrase=phrase,form=form,order=order,
            stage=food['stage'] if food else 'generic',genus=food['genus'] if food else 'none',
            text=text,ids=x.ids,spans=spans,pos=loc,
            gold=c['colors'].index(food[('skin','flesh')[role]]) if food and role<2 else -1)
    rows=[row(i,w,o,j) for i in [*range(20),-1] for w in range(2) for o in ['NP','PN'] for j in range(3 if i>=0 else 2)]
    assert len(rows)==248 and len(set(z['text'] for z in rows))==248
    docs=dict(old_run=r['run_id'],old_manifest=r['manifest_sha256'])
    if stage=='path':
        src=HERE/'result/routine-work'/parent
        pr=source(src)
        for k in ('conclusion.json','scores.npz'):
            assert file_sha(src/k)==next(a['sha256'] for a in pr['artifacts'] if a['name']==k)
        assert read(src/'questions.json')['cases']==rows
        rep=read(src/'conclusion.json')
        assert rep['pilot_pass'] and rep['eligible']
        docs.update(source=pr['run_id'],manifest=pr['manifest_sha256'],scores=file_sha(src/'scores.npz'))
        rows=[dict(v,original=j,prior_top=rep['elig_top'][v['case_id']]) for j,v in enumerate(rows) if v['case_id'] in rep['eligible']]
        assert len(rows)%4==0
    cfg=dict(stage=stage,colors=c['colors'],choices=c['choices'],heads=c['heads'],units=c['units'],docs=docs,
          criteria=CRIT,exposure='Source-backed exemplars with variants. Prior subjects and frames known; pilot and panel name-disjoint, not blind.',
          power=check_phase(.23,16,.4,.025),budget='one model, 4 GiB disk, 45 min per GPU job, exploration only',
          arms=['full'] if stage=='panel' else ARMS,foods=FOODS)
    q=dict(cases=rows,snapshot=snap,design=cfg)
    qp=D/(tag+'.questions.json');pp=D/(tag+'.plan.json')
    assert not pp.exists()
    if qp.exists():assert read(qp)==q
    else:save(qp,q)
    script=HERE/('p4440_order.py' if stage=='panel' else 'p4440_path.py')
    ident=dict(entrypoint_sha256=file_sha(script),questions_file_sha256=file_sha(qp))
    title='P4440 无给色果蔬部位 '+('双顺序行为门和原生场' if stage=='panel' else '直读、中间传递、等宽屏蔽与八头保留')
    plan=dict(schema='research_test_plan.v1',kind='real',domains=['KN'],family_ids=['food-part-order-'+stage+'-v1'],
        title=title,objective=title,principle='物名和部位交换位置，以同物两问对照整体和无名。只在合格材料检查读取。',
        hypothesis='物名与部位的直接读取贡献会随位置改变。',alternatives='仅靠物名、部位、切断的词元数或最后位置。',criteria=CRIT,
        dataset=dict(id='food-part-order-'+stage,revision=tag,content_sha256=digest(q),
               split_manifest_sha256=digest([[v['case_id'],v['stage'],v['genus']] for v in rows]),
               exposure=cfg['exposure'],case_count=len(rows),questions_file_sha256=file_sha(qp)),
        acquisition=dict(model_id=snap['model'],model_snapshot=snap['model_snapshot'],tokenizer_sha256=snap['tokenizer_sha256'],
              inputs_sha256=digest([v['ids'] for v in rows]),code_sha256=digest([file_sha(script),file_sha(Path(__file__))]),
              environment_sha256=digest(runtime_identity()),precision='CUDA BF16 SDPA',seed=4440,generation=dict(script_args=[],sampling=False,new_tokens=0),
              capture=dict(layers=list(range(41)),readouts=['first cue end','second cue end','newline','answer'],
               boundary='native BF16 all four sites at baseline kept locally with hash inventory, last token scores uploaded for all arms; no re-capture of panel fields under selective masks'),**ident),
        analysis=dict(method_version='p4440-order-'+stage+'-v1',code_sha256=file_sha(script),scoring_sha256=digest(CRIT),
            selection=cfg,required_artifact_roles=['native_field','case_results']),execution_args=[],**ident)
    validate_plan(plan)
    save(pp,plan)
    print(tag,len(rows),max(len(v['ids']) for v in rows),cfg['power'],flush=True)
if __name__=='__main__':freeze(*sys.argv[1:])
