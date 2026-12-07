"""Acquire attributed public flower/fruit facts for the preselected new-genus validation."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import monotonic
from urllib.parse import urlencode
import re
import sys

import plant_alias_sources as source
from plant_alias_organ import DIRECT, LATIN, MAPPING, norm
from green_source_shape_technical import CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha, read, save
import plant_organ_colour_layers as layers
from white_source_shape_field_preflight import lines

OUT = layers.OUT.parent / 'plant_organ_crossed_b32_v1'
METHOD = 'qwen14-plant-organ-crossed-b32-new-genera.v1'
# Binomials only. Palette, alias and eligibility are drawn exclusively from the sources.
POOL = """
Aquilegia canadensis;Actaea pachypoda;Aconitum napellus;Anemone canadensis;Clematis virginiana;Helleborus orientalis;Ranunculus acris;Thalictrum dioicum;Delphinium tricorne;Hepatica americana
Trillium erectum;Smilax rotundifolia;Maianthemum racemosum;Clintonia borealis;Prosartes lanuginosa;Streptopus amplexifolius;Disporum sessile;Medeola virginiana;Arisaema triphyllum;Dracunculus vulgaris;Arum italicum;Symplocarpus foetidus;Calla palustris
Phytolacca americana;Callicarpa americana;Dichondra repens;Duranta erecta;Clerodendrum trichotomum;Lantana camara;Vitex agnus-castus;Verbena hastata;Ajuga reptans;Scutellaria lateriflora;Salvia officinalis;Monarda didyma;Nepeta cataria;Ocimum basilicum;Mentha spicata
Caladium bicolor;Anthurium andraeanum;Alocasia macrorrhizos;Monstera deliciosa;Dieffenbachia seguine;Philodendron hederaceum;Zantedeschia aethiopica;Colocasia esculenta;Spathiphyllum wallisii
Chionanthus virginicus;Forestiera ligustrina;Osmanthus fragrans;Fontanesia phillyreoides;Ehretia acuminata;Cordia sebestena;Aucuba japonica;Garrya elliptica;Helwingia japonica;Nyssa sylvatica;Davidia involucrata;Alangium platanifolium
Euonymus americanus;Celastrus scandens;Paxistima myrsinites;Staphylea trifolia;Ptelea trifoliata;Skimmia japonica;Ruta graveolens;Orixa japonica;Choisya ternata;Hovenia dulcis;Frangula alnus;Rhamnus cathartica;Ceanothus americanus;Ziziphus jujuba;Berchemia scandens
Photinia villosa;Pyracantha coccinea;Cotoneaster horizontalis;Chaenomeles speciosa;Rosa rugosa;Geum canadense;Agrimonia eupatoria;Spiraea japonica;Physocarpus opulifolius;Kerria japonica;Sibbaldiopsis tridentata;Gillenia trifoliata;Potentilla indica;Rhaphiolepis indica
Melia azedarach;Toona sinensis;Swietenia mahagoni;Phellodendron amurense;Ailanthus altissima;Stachyurus praecox;Stephanandra incisa;Calycanthus floridus;Chimonanthus praecox;Illicium floridanum;Schisandra chinensis;Kadsura japonica;Decaisnea fargesii;Akebia quinata;Stauntonia hexaphylla
Mitchella repens;Galium aparine;Richardia scabra;Psychotria nervosa;Hamelia patens;Pentas lanceolata;Serissa japonica;Sarcocephalus latifolius;Buttonia natalensis;Oplopanax horridus;Aralia spinosa;Panax quinquefolius;Hedera helix;Fatsia japonica;Eleutherococcus senticosus
Sarcococca confusa;Buxus sempervirens;Daphniphyllum macropodum;Daphne mezereum;Dirca palustris;Elaeagnus umbellata;Shepherdia canadensis;Hippophae rhamnoides;Morella cerifera;Comptonia peregrina;Broussonetia papyrifera;Maclura pomifera;Celtis occidentalis;Ulmus americana;Zelkova serrata;Planera aquatica
Erythrina herbacea;Gymnocladus dioicus;Cladrastis kentukea;Baptisia australis;Lupinus perennis;Apios americana;Chamaecrista fasciculata;Senna marilandica;Albizia julibrissin;Laburnum anagyroides;Styphnolobium japonicum;Indigofera amblyantha;Amorpha fruticosa;Caragana arborescens;Spartium junceum;Cytisus scoparius;Ulex europaeus
Belamcanda chinensis;Iris domestica;Iris foetidissima;Lilium superbum;Hemerocallis fulva;Hesperaloe parviflora;Cordyline australis;Nolina microcarpa;Dianella tasmanica;Aspidistra elatior;Liriope muscari;Ophiopogon japonicus
Ruscus aculeatus;Chlorophytum comosum;Crinum americanum;Narcissus pseudonarcissus;Galanthus nivalis;Leucojum aestivum;Amaryllis belladonna;Canna indica;Musa acuminata;Strelitzia reginae;Hedychium coronarium;Alpinia zerumbet
Eryngium yuccifolium;Angelica atropurpurea;Zizia aurea;Osmorhiza longistylis;Sanicula canadensis;Heracleum maximum;Pastinaca sativa;Petroselinum crispum;Sium suave
Clethra alnifolia;Itea virginica;Fothergilla gardenii;Loropetalum chinense;Corylopsis spicata;Parrotia persica;Enkianthus campanulatus;Kalmia latifolia;Leucothoe fontanesiana;Pieris japonica;Oxydendrum arboreum;Erica carnea;Calluna vulgaris;Zenobia pulverulenta
Styrax japonicus;Halesia carolina;Symplocos tinctoria;Heteromeles arbutifolia;Calophyllum inophyllum;Clusia rosea;Clusia major;Hypericum prolificum;Garcinia mangostana;Clerodendrum bungei;Baccaurea ramiflora
Euscaphis japonica;Hydrangea arborescens;Deutzia gracilis;Philadelphus coronarius;Carpenteria californica;Abelia chinensis;Weigela florida;Kolkwitzia amabilis;Diervilla lonicera;Linnaea borealis
"""


def history():
    checked_dir(OUT, 2**30, operation='花果新属材料与原场')
    client = Client(CENTER, token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    queries = {}
    for key,value in [('method',METHOD),('q','花果'),('q','同一植物'),('q','花色与果色')]:
        result = client.request('/runs?'+urlencode({key:value,'limit':100}))
        queries[value] = dict(total=result['total'],matches=[(x['id'],x.get('title')) for x in result['items']])
    if queries[METHOD]['total']:
        raise ValueError('Already registered. Inspect the existing run before resuming.')
    loc = read(layers.OUT/'run-location.json')
    receipt = client.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    parent = read(layers.OUT/'readback.json')
    if receipt['receipt_sha256']!=parent['receipt_sha256'] or not receipt['readback_verified']:
        raise ValueError('Layer archive identity mismatch')
    qs = lines(source.OUT/'panel.jsonl')
    previous = sorted(set(t.split()[0] for t in source.taxa()) | {q['genus'] for q in qs}
                      | {q['foil']['genus'] for q in qs}
                      | {q['genus'] for q in lines(layers.OUT.parent/'plant_part_color_material_v1/questions.jsonl')})
    names = sorted(t for t in {x.strip() for x in re.split('[;\n]',POOL) if x.strip()} if t.split()[0] not in previous)
    save(OUT/'source-freeze.json',dict(names=names,exclude_genera=previous,query=queries,parent=parent['receipt_sha256'],
        pick='one species per eligible genus, hash rank, truncated at 48; require >=22 genera; no model outputs used',
        source_code=file_sha(Path(__file__)),collector=file_sha(Path(source.__file__))))
    print('Search complete, prospective species',len(names),flush=True)


def collect():
    frozen = read(OUT/'source-freeze.json')
    if frozen['source_code']!=file_sha(Path(__file__)) or frozen['collector']!=file_sha(Path(source.__file__)):
        raise ValueError('Source rules changed')
    names = frozen['names']
    original = source.OUT
    checked_dir(OUT/'source',48*2**20,operation='新植物属公开事实字段')
    start = monotonic()
    try:
        source.OUT=OUT
        with ThreadPoolExecutor(max_workers=3) as pool, (OUT/'source-progress.log').open('a',encoding='utf-8') as stream:
            futures = {pool.submit(source.obtain,name):name for name in names}
            for i,future in enumerate(as_completed(futures),1):
                state=future.result()
                if i==1 or i%8==0 or i==len(names):
                    elapsed=monotonic()-start
                    msg=f'Public botanical facts {i}/{len(names)} elapsed={elapsed:.0f}s ETA={elapsed*(len(names)-i)/i:.0f}s last={state}'
                    print(msg,flush=True)
                    print(msg,file=stream,flush=True)
    finally:
        source.OUT=original
    # Alias uniqueness is checked against old and new source panels together.
    records=[read(OUT/'source'/('-'.join(n.lower().split())+'.json')) for n in names]
    aliases=defaultdict(set)
    for r in records+[read(p) for p in (original/'source').glob('*.json')]:
        for a in r.get('aliases',[]):
            aliases[norm(a)].add(r.get('page_name'))
    roster=[]
    exclusions=[]
    for r in records:
        name=r['taxon']
        compatible=[]
        for a in r.get('aliases',[]):
            k=norm(a)
            count=sum(norm(z['name'])==k for z in r.get('english',[]))
            if (count and re.fullmatch(r"[A-Za-z][A-Za-z '\-]{1,55}",a) and not DIRECT.search(k)
                    and set(k.split()).isdisjoint(name.lower().split()) and len(aliases[k])==1 and 'cultivar' not in k):
                compatible.append((-count,len(a),a))
        raw={part:r.get('fields',{}).get(part.title()+' Color',[]) for part in ('flower','fruit')}
        colors={p:sorted({MAPPING[v] for v in vals if v in MAPPING}) for p,vals in raw.items()}
        reason=None
        if r['state']!='accepted' or not r.get('gbif_match',{}).get('family'): reason=r['state']
        elif LATIN.search(name.split()[1]): reason='Latin hue cue'
        elif not compatible: reason='missing unambiguous corroborated cue-free alias'
        elif any(not vals or len(colors[p])>3 or any(v not in MAPPING for v in vals) for p,vals in raw.items()): reason='missing, ambiguous or broad organ palette'
        elif set(colors['flower'])&set(colors['fruit']): reason='overlapping organ palettes'
        if reason:
            exclusions.append(dict(taxon=name,reason=reason))
        else:
            roster.append(dict(taxon=name,genus=name.split()[0],alias=min(compatible)[2],gbif=r['gbif_match']['usageKey'],
                family=r['gbif_match']['family'],raw=raw,colors=colors,url=r['resolved_page'],gbif_url=r['vernacular_url'],source_sha=r['page_sha256']))
    unique={}
    for r in sorted(roster,key=lambda q:digest('flower-fruit-crossed-b32|'+q['taxon'])):
        unique.setdefault(r['genus'],r)
    selected=list(unique.values())[:48]
    save(OUT/'material.json',dict(total=len(records),states=dict(Counter(r['state'] for r in records)),
        exclusions=exclusions,eligible_species=len(roster),eligible_genera=len(unique),roster=selected,material_gate=len(selected)>=22))
    print('Eligible genera',len(unique),'selected',len(selected),flush=True)


if __name__=='__main__':
    {'history':history,'collect':collect}[sys.argv[1]]()
