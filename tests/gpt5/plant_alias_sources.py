"""Collect only attributed botanical facts, without storing page text or photographs."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
from html import unescape
import json
from pathlib import Path
import re
import sys
import time
import requests
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save

OUT=ROOT/'tests/gpt5/result/plant_alias_organ_v1'
# Household crops, commonly planted garden trees/shrubs/herbs and their close relatives.
# Listing a name here does not assign a colour or a vernacular identity.
POOL="""
Solanum lycopersicum;Solanum melongena;Solanum tuberosum;Solanum dulcamara;Capsicum annuum;Physalis peruviana;Physalis philadelphica;Lycium barbarum
Cucumis sativus;Cucumis melo;Cucurbita pepo;Cucurbita maxima;Citrullus lanatus;Lagenaria siceraria;Momordica charantia
Malus domestica;Malus angustifolia;Pyrus communis;Pyrus pyrifolia;Prunus avium;Prunus persica;Prunus domestica;Prunus armeniaca;Prunus cerasus;Prunus serotina;Cydonia oblonga;Eriobotrya japonica;Fragaria vesca;Rubus idaeus;Rubus occidentalis;Amelanchier canadensis;Crataegus monogyna;Sorbus aucuparia;Aronia melanocarpa;Mespilus germanica
Morus alba;Morus rubra;Ficus carica;Ficus elastica;Artocarpus heterophyllus;Artocarpus altilis
Citrus limon;Citrus reticulata;Citrus maxima;Poncirus trifoliata;Zanthoxylum americanum
Punica granatum;Lagerstroemia indica;Lythrum salicaria;Diospyros kaki;Diospyros virginiana;Diospyros lotus
Carica papaya;Persea americana;Laurus nobilis;Lindera benzoin;Sassafras albidum;Cinnamomum verum
Mangifera indica;Pistacia vera;Rhus typhina;Cotinus coggygria;Toxicodendron radicans
Vitis vinifera;Vitis rotundifolia;Vitis labrusca;Parthenocissus quinquefolia;Parthenocissus tricuspidata
Olea europaea;Ligustrum vulgare;Fraxinus americana;Forsythia suspensa;Jasminum officinale;Syringa vulgaris
Psidium guajava;Acca sellowiana;Syzygium jambos;Myrtus communis;Eugenia uniflora
Corylus avellana;Corylus americana;Betula pendula;Alnus glutinosa;Carpinus caroliniana
Juglans regia;Juglans nigra;Carya illinoinensis;Carya ovata
Passiflora edulis;Passiflora incarnata;Actinidia deliciosa;Actinidia arguta
Ilex aquifolium;Ilex opaca;Ilex verticillata;Ilex vomitoria;Ilex glabra
Cornus florida;Cornus mas;Cornus kousa;Cornus sanguinea
Sambucus nigra;Sambucus canadensis;Viburnum opulus;Viburnum tinus;Viburnum lentago
Lonicera japonica;Lonicera sempervirens;Symphoricarpos albus;Leycesteria formosa
Berberis vulgaris;Berberis thunbergii;Mahonia aquifolium;Nandina domestica;Podophyllum peltatum
Ginkgo biloba;Taxus baccata;Juniperus communis;Juniperus virginiana
Asparagus officinalis;Convallaria majalis;Polygonatum biflorum;Yucca filamentosa;Agave americana
Papaver somniferum;Papaver rhoeas;Sanguinaria canadensis;Eschscholzia californica
Helianthus annuus;Cynara scolymus;Lactuca sativa;Taraxacum officinale
Phaseolus vulgaris;Pisum sativum;Vicia faba;Glycine max;Arachis hypogaea;Ceratonia siliqua;Tamarindus indica;Gleditsia triacanthos;Cercis canadensis;Wisteria sinensis;Robinia pseudoacacia
Daucus carota;Coriandrum sativum;Foeniculum vulgare;Anethum graveolens;Apium graveolens
Coffea arabica;Gardenia jasminoides;Cephalanthus occidentalis;Morinda citrifolia
Theobroma cacao;Hibiscus sabdariffa;Abelmoschus esculentus;Tilia cordata
Camellia sinensis;Camellia japonica;Stewartia pseudocamellia
Arbutus unedo;Vaccinium macrocarpon;Vaccinium corymbosum;Gaultheria procumbens;Arctostaphylos uva-ursi
Ribes uva-crispa;Ribes nigrum;Ribes rubrum;Hamamelis virginiana;Liquidambar styraciflua
Magnolia grandiflora;Magnolia virginiana;Liriodendron tulipifera;Asimina triloba;Annona cherimola
Acer palmatum;Acer saccharum;Aesculus hippocastanum;Litchi chinensis;Koelreuteria paniculata
Phoenix dactylifera;Cocos nucifera;Chamaerops humilis;Sabal palmetto
"""
def taxa():return sorted({v.strip() for v in re.split('[;\n]',POOL) if v.strip()})

def request(url,params=None):
    for i in range(3):
        try:
            r=requests.get(url,params=params,timeout=(7,14),headers={'User-Agent':'AI2050-botanical-research/1.0'})
            if r.status_code==404:return r
            r.raise_for_status();return r
        except requests.RequestException:
            if i==2:raise
            time.sleep(1+i)

def strip(s):return ' '.join(unescape(re.sub(r'<[^>]+>',' ',s)).split())
def obtain(name):
    path=OUT/'source'/('-'.join(name.lower().split())+'.json')
    if path.exists():
        old=json.loads(path.read_bytes())
        if not old.get('error'):return old['state']
    url='https://plants.ces.ncsu.edu/plants/'+'-'.join(name.lower().split())+'/'
    rec=dict(taxon=name,url=url,time=datetime.now(timezone.utc).isoformat(),state='missing')
    try:
        r=request(url);rec['http']=r.status_code
        if r.status_code==200:
            html=r.content.decode('utf-8',errors='replace')
            latin=re.search(r'<h1[^>]*>\s*<em>(.*?)</em>',html,re.S)
            names=re.search(r'Common Name\(s\):(.{0,600}?)<ul[^>]*>(.*?)</ul>',html,re.S)
            fields={}
            for attr in ('Flower Color','Fruit Color'):
                m=re.search(r'<dt>\s*'+attr+r':\s*</dt>(.*?)(?:<dt>|</dl>)',html,re.S)
                fields[attr]=[strip(v) for v in re.findall(r'<dd[^>]*>(.*?)</dd>',m[1],re.S)] if m else []
            rec.update(page_name=strip(latin[1]) if latin else None,page_sha256=hashlib.sha256(r.content).hexdigest(),resolved_page=r.url,
                aliases=[strip(v) for v in re.findall(r'<a\b[^>]*>(.*?)</a>',names[2],re.S)] if names else [],fields=fields)
            if rec['page_name']==name and rec['aliases']:
                mat=request('https://api.gbif.org/v1/species/match',dict(name=name,kingdom='Plantae',strict='true')).json()
                rec['gbif_match']={k:mat.get(k) for k in ('usageKey','acceptedUsageKey','canonicalName','matchType','status','rank','family','confidence')}
                if mat.get('matchType')=='EXACT' and mat.get('canonicalName')==name and mat.get('rank')=='SPECIES' and mat.get('status')=='ACCEPTED':
                    key=mat['usageKey'];vurl=f'https://api.gbif.org/v1/species/{key}/vernacularNames'
                    response=request(vurl,dict(limit=1000)).json()
                    rec.update(vernacular_url=vurl,gbif_truncated=not response.get('endOfRecords',True),
                        english=[dict(name=z.get('vernacularName'),source=z.get('source'),preferred=z.get('preferred')) for z in response.get('results',[]) if z.get('language') in ('eng','en') and z.get('vernacularName')],state='accepted')
    except Exception as exc:rec.update(error=type(exc).__name__,state='transport_error')
    save(path,rec);return rec['state']

if __name__=='__main__':
    checked_dir(OUT/'source',256*2**20,operation='实名与器官颜色事实字段')
    assert (OUT/'center-history.json').is_file()
    from collections import Counter
    counts=Counter();start=time.monotonic();names=taxa()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,state in enumerate(pool.map(obtain,names),1):
            counts[state]+=1
            if i==1 or i%10==0 or i==len(names):
                elapsed=time.monotonic()-start
                print(i,len(names),round(elapsed),round(elapsed*(len(names)-i)/i),dict(counts),flush=True)
