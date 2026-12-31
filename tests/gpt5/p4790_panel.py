"""GLM-4 only, independent donors vs fixed positive and negative recipients."""
from p4789_panel import *
import json
R=P/'p4790';prev=P/'p4789';atlas=ROOT/'research/gpt5/native_atlas/p4790'
names="""
ornamental zinnia gardenia marigold carnation peony tulip daisy daffodil rose orchid iris pansy violet sunflower lavender jasmine geranium magnolia azalea camellia dahlia hydrangea buttercup lilac lily
ornamental ranunculus cyclamen poinsettia columbine impatiens dianthus fuchsia candytuft clematis gerbera sweet_william agapanthus yarrow primula heather lantana salvia alyssum larkspur calendula
ornamental cosmos celosia gazania begonia wisteria tuberose alstroemeria lobelia hollyhock verbena bleeding_heart crocus zantedeschia bluebell gardenia
ornamental rudbeckia plumeria anthurium lisianthus phlox calla_lily canna garden_pink scabiosa nicotiana heliotrope nasturtium campanula balloon_flower clarkia coreopsis columbine
ornamental aquilegia amaranth statice spirea garden_mum rhododendron narcissus trillium garden_balsam vinca periwinkle portulaca sweet_alyssum daylily gloxinia dianthus verbascum primrose ranunculus
ornamental scilla daffodil anemone zinnia astilbe lupin oleander snowdrop garden_rose lilac_bush garden_lily tiger_lily gentian cleome mimosa jasmine_vine petunia
foliage fern maidenhair_fern bracken horsetail moss liverwort clubmoss hornwort sphagnum quillwort whisk_fern staghorn_fern tree_fern maidenhair bristle_fern royal_fern aquatic_fern
foliage cactus succulent grass ivy nettle bamboo clover weed shrub reed sedge rush thistle vine creeper houseplant yucca aloe hosta bromeliad philodendron monstera dracaena croton caladium calathea pothos fiddle-leaf_fig spider_plant snake_plant dieffenbachia rubber_plant agave echeveria jade_plant
herb basil thyme rosemary parsley coriander sage cilantro mint chive oregano dill tarragon spearmint peppermint marjoram lemongrass catnip fennel sorrel watercress chamomile chicory comfrey mugwort valerian ginseng turmeric savory wormwood licorice wasabi horseradish bay_laurel chervil anise
crop carrot potato onion cabbage tomato beetroot cucumber spinach leek lettuce turnip garlic radish broccoli cauliflower asparagus artichoke zucchini pumpkin eggplant okra squash celery parsnip kale bean lentil peanut soybean sweet_potato pea yam shallot rhubarb bok_choy beet chickpea wheat barley rice oat millet rye maize sorghum
woody acacia alder ash beech juniper yew poplar dogwood hickory teak walnut conifer palm chestnut fig banyan linden fir aspen tamarack mahogany arborvitae locust mulberry hackberry hawthorn ginkgo
raptor falcon hawk eagle owl buzzard kite osprey harrier vulture peregrine sparrowhawk barn_owl golden_eagle goshawk bald_eagle
waterbird duck swan goose gull pelican heron puffin stork flamingo loon penguin seagull kingfisher egret cormorant albatross
seat chair stool sofa armchair recliner loveseat ottoman chaise pouf beanbag deckchair banquette swivel_chair lawn_chair
storage cupboard desk sideboard dresser wardrobe shelf cabinet bookcase armoire nightstand workbench bureau credenza trunk locker pantry
"""
def panel():
    oldnames={x['name'] for x in read(prev/'panel.json')}
    oldnames.update(x['name'] for x in read(P/'p4788/panel.json'))
    seen=set();rows=[]
    def put(n,group,role):
        h=article(n).capitalize()
        rows.append(dict(id=len(rows),name=n,group=group,role=role,direct=any(w in n for w in ['flower','plant','bird','furniture']),prompts=[h+' is a type of',h+' is a kind of']))
        seen.add(n)
    for n in ['dandelion','nasturtium']:put(n,'ornamental','anchor')
    for ln in names.strip().splitlines():
        g,*items=ln.split()
        for n in items:
            n=n.replace('_',' ')
            if n not in oldnames|seen:put(n,g,'new')
    return rows
def make(i,f,arm,source=None):
    return dict(seq=i*2+f,row=i,form=f,arm=arm,source=source,tokens=[],text='',stop=None,logit=[],lp=[],rival=[])
def screen(rows):
    return [make(r['id'],f,a)for r in rows for f in range(2)for a in ['raw','off','active','legacy']+(['restore']if r['id']<10 else [])]
def verify():
    check_write(R,10<<30);R.mkdir(exist_ok=True);assert not (R/'seal.json').exists()
    h={k:v for k,v in read(prev/'verified.json').items()if 'glm4-9b-chat-hf' in k}
    assert len([k for k in h if k.endswith('safetensors')])==describe('glm')['shards']
    for k,v in h.items():assert sha(ROOT/k)==v,k
    for k,v in read(prev/'final.json')['sha256'].items():assert sha(ROOT/k)==v,k
    for f in [prev/'final.json',prev/'glm.json',prev/'panel.json',P/'p4788/panel.json',ROOT/'tools/power_analysis.py',ROOT/'.venv/Lib/site-packages/transformers/models/glm4/modeling_glm4.py',*[src/(k+'.py')for k in 'p4752_sources p4722_panel p4609_stream p4612_base p4667_run p4787_retry research_models p4788_audit p4789_run p4789_panel p4789_verify'.split()]]:
        h[str(f.relative_to(ROOT))]=sha(f)
    write(R/'verified.json',h)
def prepare():
    rows=panel();doc=read(prev/'glm.json')
    assert describe('glm')==doc['model'] and doc['shared']==[6493,1925,13179,1522,8263,2932,3664,1324,13440]
    tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    doc['seq']=[];doc['spans']=[]
    for r in rows:
        for text in r['prompts']:
            rep=tk.encode(text);s=text.lower().rindex(r['name']);span=[j for j,(a,b) in enumerate(rep.offsets)if b>s and a<s+len(r['name'])]
            assert span and rep.ids[-1]==315
            doc['seq'].append(rep.ids);doc['spans'].append(span)
    print(len(rows),collections.Counter(x['group']for x in rows),len(screen(rows)),max(map(len,doc['seq'])),doc['model'],doc['ctrl'])
    write(R/'panel.json',rows);write(R/'glm.json',doc)
    write(R/'power.json',dict(pairedNeeded=n_required(.15,.20,.05,.80),planned='descriptive screen and donor cross, no confirmatory power claim'))
if __name__=='__main__':
    assert not (R/'seal.json').exists()
    if 'seal'in sys.argv:
        files=[R/'verified.json',R/'panel.json',R/'glm.json',R/'protocol.md',R/'power.json',src/'p4790_run.py',src/'p4790_panel.py',src/'p4790_cross.py']
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    else:verify();prepare()
