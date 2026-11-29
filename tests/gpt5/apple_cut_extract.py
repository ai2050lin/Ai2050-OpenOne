"""Extract published observations; independently check workbook cells and the two study rosters."""
from collections import Counter
from datetime import date
from hashlib import sha256
from io import BytesIO
import re
from zipfile import ZipFile
from lxml import etree, html
from openpyxl import load_workbook
from pypdf import PdfReader
from apple_cut_sources import D,TMP
from apple_flesh_fetch import read, save

CNS='https://doi.org/10.1111/ijfs.15575'
ITS='https://doi.org/10.3390/foods10010186'
ESS='https://doi.org/10.3389/fpls.2025.1623195'
ES0='https://doi.org/10.17660/ActaHortic.2023.1362.64'
def words(node):
    return ' '.join(''.join(node.itertext()).split())
def names(s):
    return re.findall('‘([^’]+)’',s)
def first(seq):
    a=list(seq);assert len(a)==1;return a[0]

def china():
    x=html.fromstring((TMP/'china-article.bin').read_bytes())
    para=words(first(x.xpath('//p[contains(.,"At first glance")]')))
    white, yellow=para.split('and fifteen cultivars of yellow-fleshed apples, including ')
    a,b=names(white),names(yellow.split('After 0.5 h')[0])
    method=words(first(x.xpath('//p[contains(.,"Oregon Spur II") and contains(.,"commercial ripening")]')))
    assert set(names(method.split('which were freshly harvested')[0]))==set(a+b) and len(a)==8 and len(b)==15
    pca=words(first(x.xpath('//p[contains(.,"All of the white-fleshed apple, except")]')))
    keep=names(pca.split('According to the results, seven white-fleshed')[1])
    assert len(keep)==19
    return [dict(name=n,T0_author_label=hue,retained_in_authors_PCA_followup=n in keep,
         reference=CNS,cohort='China orchards; commercial ripeness, transported to cold storage at 1 °C within 48 h',
         observations='author classification immediately after slicing; 9 apples/cultivar per sampling point, 3 biological replications',
         post_cut_minutes=[0,30]) for ns,hue in [(a,'white'),(b,'yellow')] for n in ns]

def italy():
    x=etree.parse(str(TMP/'italy-xml.bin'))
    ts=x.xpath('//table-wrap[label="Table 2"]//tbody/tr/td[1]')
    shown=[t for n in ts for t in names(words(n))]
    # Names in the sampling section supersede the parent-strain table shorthand.
    orig=words(first(x.xpath('//p[contains(.,"Nagafu 12") and contains(.,"Selected cultivars")]')))
    assert len(shown)==14 and 'Nagafu 12' in orig and 'Mondial Gala' in orig
    mapping={'Fuji':'Nagafu 12','M. Gala':'Mondial Gala','G. Delicious':'Golden Delicious'}
    s=read(D/'acquisitions.json')
    with ZipFile(TMP/'italy-supp.bin') as z:
        pdf=z.read(first(k for k in z.namelist() if k.endswith('s001.pdf')))
    texts=[' '.join(p.extract_text().split()) for p in PdfReader(BytesIO(pdf)).pages]
    assert len(texts)==3 and 'Phenolic compound concentrations' in texts[1]
    save(D/'italy-supp-check.json',dict(sha256=sha256(pdf).hexdigest(),package_sha=s['italy-supp']['sha'],
        pages=['Figure S1: enzyme activity','Table S1: phenolic concentrations by time','Table S2: standard deviations of phenolic concentrations'],
        result='Table S1 was visually inspected, concentrations and browning severity cannot supply T0 colour categories.'))
    return [dict(name=mapping.get(n,n),listed_as=n,reference=ITS,stages_minutes=[0,60,1440],
        fruit_per_cultivar=5,replicate_region='equatorial cut',T0_author_label=None,
        sample='Bologna orchard in 2005, commercial harvest, 0–2 °C storage; study averaged starch index range 6–10',
        kind='instrument coordinates recorded by authors; figure 1 shows changes; table shading classifies browning severity') for n in shown]

def spain():
    with ZipFile(TMP/'spain-supp.bin') as z:
        data=z.read('Table1.xlsx')
    (D/'spain-Table1.xlsx').write_bytes(data)
    ws=load_workbook(BytesIO(data),read_only=True,data_only=True).active
    matrix=list(ws.values);header=matrix[2]
    assert header[0:6]==('Genetic Group','Centre','Accession Name','Accession type','Growing site','Year')
    assert header[8:11]==('ΔBI30','ΔBI60','SEB_ΔBI') and header[48]=='Color'
    x=etree.parse(str(TMP/'spain-xml.bin'))
    colour=first(x.xpath('//supplementary-material[@id="SF3"]'))
    assert 'peel coloration' in words(colour)
    out=[]
    for line, r in enumerate(matrix[3:],4):
        if not r[2]:continue
        assert r[5] in (2020,2021,2022,2023)
        dt=r[6]
        out.append(dict(row=line,genetic_group=r[0],centre=r[1],name=r[2],accession_type=r[3],site=r[4],
           year=r[5],harvest_date=dt.isoformat() if isinstance(dt,date) else dt,starch=r[7],delta_bi30=r[8],
           delta_bi60=r[9],oxidation_speed=r[10],peel_color=r[48],T0_author_label=None,reference=ESS))
    # Independently read accession/group, year, both ΔBI columns and peel column from raw OOXML.
    with ZipFile(BytesIO(data)) as z:
        ss=etree.fromstring(z.read('xl/sharedStrings.xml')); strings=[''.join(s.itertext()) for s in ss]
        sh=etree.fromstring(z.read('xl/worksheets/sheet1.xml'))
        byrow={int(r.get('r')):r for r in sh.iter('{*}row')}
        for row in out:
            ix=row['row'];cells={c.get('r'):c for c in byrow[ix].iter('{*}c')}
            for col,key in [('A','genetic_group'),('C','name'),('F','year'),('I','delta_bi30'),('J','delta_bi60'),('AW','peel_color')]:
                c=cells.get(col+str(ix)); val=c.find('{*}v') if c is not None else None
                raw=val.text if val is not None else None
                if raw is not None:
                    raw=strings[int(raw)] if c.get('t')=='s' else float(raw)
                assert raw==row[key],(ix,key,raw,row[key])
    coded=[r for r in out if isinstance(r['delta_bi30'],(int,float)) and isinstance(r['delta_bi60'],(int,float))]
    stats=dict(rows=len(out),distinct_names=len({r['name'] for r in out}),centre_names=len({(r['centre'],r['name']) for r in out}),
        genotypes=len({r['genetic_group'] for r in out}),rows_with_both_deltas=len(coded),groups_with_both_deltas=len({r['genetic_group'] for r in coded}),
        by_year=dict(Counter(r['year'] for r in out)),paired_delta_years=dict(Counter(r['year'] for r in coded)),
        peel_values=dict(Counter(str(r['peel_color']) for r in out)),columns=list(header),sha256=sha256(data).hexdigest(),
        independent_cells=len(out)*6,source=ESS,attribution='Bielsa et al., Frontiers in Plant Science (2025), corrected 10 October 2025, CC BY 4.0. Table S1 in Europe PMC supplementary package.')
    save(D/'spain-sheet-check.json',stats)
    return out

def early_spain():
    # Four factual columns were independently read across the original authors' Table 2.
    subset = [
        ('Gala',8.3,10.0,13.9,17.2),('Mondial Gala',8.3,9.6,10.4,12.2),('Royal Gala',8.6,10.6,13.4,17.5),
        ('Galaxy',9.5,12.4,17.2,23.3),('Gala Must',11.6,12.8,18.7,22.3),('Fuji',11.2,12.7,16.5,19.6),
        ('Golden Supreme',4.4,5.4,5.2,6.8),('Golden Delicious',8.3,10.3,11.9,15.9),('Pinkgold',17.5,19.9,25.5,30.7),
        ('Pink Lady',10.9,13,12.2,15.2),('Pinova',11.6,13.6,17.9,21.6),('Espriega',10.8,12,12.7,14.1),
        ('Reinette Blanche',11.5,13.5,17.9,21.1),('Reinette Gris',14.7,17.3,20.9,25),('Verde Doncella',13.5,16.8,27.7,35.2)]
    save(D/'spain-study-check.json',dict(source=ES0,repository='https://academica-e.unavarra.es/entities/publication/7439f5fb-7a09-4a5b-add6-7264a67148f6',
       read_method='indexed author manuscript tables and methods; direct local repository request did not return an available robots policy',
       abstract_entries=143,abstract_reference_count=16,methods_entries=142,methods_reference_count=15,genotypes=104,
       T0='photos acquired, lower equatorial halves of ten fruit; starch >6, one week in storage at 5 °C',
       t30_dbi_class_counts=[31,75,29,4,3],published_T0_basic_labels=None,accession_level_T0_images_obtained=0,
       relation='Same sites, researchers and 2020–21 measurement period as later data. Link related cohorts; exact same fruits cannot be determined from these records.'))
    return [dict(name=n,delta_e30=e1,delta_e60=e2,delta_bi30=b1,delta_bi60=b2,reference=ES0,T0_author_label=None) for n,e1,e2,b1,b2 in subset]

def extract():
    assert (D/'registration.json').exists()
    sources=read(D/'acquisitions.json')
    for k,v in sources.items():
        if v.get('sha'):assert sha256((TMP/(k+'.bin')).read_bytes()).hexdigest()==v['sha']
    for file,fn in [('china',china),('italy',italy),('spain',spain),('spain-reference',early_spain)]:
        data=fn();save(D/(file+'-observations.json'),data);print(file,len(data),flush=True)
if __name__=='__main__':extract()
