"""Extract reference fields from season handbooks; retained source data are limited to facts."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from io import BytesIO
from urllib.request import Request, urlopen
import hashlib
import json
import re
import sys
import time
import logging

import pdfplumber
from lxml import html
OUT=Path(__file__).resolve().parents[2]/'tests/gpt5/result/club_home_shirt_identity_v1'
URL={
'en18':'https://thepfsa.co.uk/wp-content/uploads/2018/12/PL_Handbook_2018-19_Digital.pdf',
'en18_publisher':'https://premierleague-static-files.s3.amazonaws.com/premierleague/document/2018/09/19/ef4c62c9-6b19-4189-a064-d212cbf68ce7/PL_Handbook_2018-19_Digital.pdf',
'en17':'https://premierleague-static-files.s3.amazonaws.com/premierleague/document/2017/08/11/c494a26e-b573-41e4-bcd2-daf0ca76a00d/PL_Handbook_2017-18_Digital-4-.pdf',
'en19':'https://premierleague-static-files.s3.amazonaws.com/premierleague/document/2019/08/02/add6ee50-25c6-4474-8854-edf8a56c23c1/2019-20-PL-Handbook-020819.pdf',
'it18':'https://img.legaseriea.it/vimages/16fdc2fa3a171380/all._circolare_confondibilit___colori_divise.pdf',
'pa':'https://jerseyeveningpost.com/uksport/2018/07/30/premier-league-kit-parade-all-20-home-shirts-rated/',
'it_review':'https://www.passionemaglie.it/maglie-serie-a-2018-2019/',
'fr_review':'https://www.footpack.fr/101254-maillots-2018-2019-de-ligue-1-conforama',
'es_review':'https://as.com/showroom/2018/08/17/portada/1534496303_996405.html',
'de_review':'https://sport.sky.de/fussball/artikel/so-viel-kosten-die-heimtrikots-der-bundesligisten/11440528/33896',
'en_official':'https://www.premierleague.com/en/news/704602'}
def save(path,data):path.write_text(json.dumps(data,ensure_ascii=False),'utf8')

def run(key,url):
    tmp=OUT/'review-cache';tmp.mkdir(exist_ok=True)
    req=Request(url,headers={'User-Agent':'Mozilla/5.0 (compatible; AI2050 material review)'})
    with urlopen(req,timeout=45) as f:b=f.read(64*2**20+1)
    if len(b)>64*2**20:raise ValueError('file limit')
    sha=hashlib.sha256(b).hexdigest()
    if b[:4]==b'%PDF':
        data=[]
        with pdfplumber.open(BytesIO(b)) as doc:
            for i,page in enumerate(doc.pages[:60] if key.startswith('en') else doc.pages[:1]):
                text=page.extract_text() or ''
                if key=='it18' or (re.search(r'Home [Kk]it',text,re.I) and 'Shirt' in text):
                    data.append({'page':i+1,'width':page.width,'height':page.height,'words':page.extract_words()})
                page.close()
        save(tmp/(key+'.json'),data)
    else:
        doc=html.fromstring(b)
        for el in doc.xpath('//script|//style|//nav|//footer|//aside'):el.drop_tree()
        tags=doc.xpath('//article//*[self::h2 or self::h3 or self::p]') or doc.xpath('//main//*[self::h2 or self::h3 or self::p]') or doc.xpath('//h2|//h3|//p')
        (tmp/(key+'.txt')).write_text('\n'.join(re.sub(r'\s+',' ',e.text_content()).strip() for e in tags),'utf8')
    return {'url':url,'sha256':sha,'size':len(b),'success':True}

if __name__=='__main__':
    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    assert (OUT/'registration.json').is_file()
    dest=OUT/'kit-sources.json';data=json.loads(dest.read_text('utf8')) if dest.exists() else {}
    now=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        fs={pool.submit(run,k,u):k for k,u in URL.items() if (not sys.argv[1:] or k in sys.argv[1:]) and not data.get(k,{}).get('success')}
        for f in as_completed(fs):
            k=fs[f]
            try:data[k]=f.result()
            except Exception as e:data[k]={'url':URL[k],'success':False,'error':str(e)}
            save(dest,data);print(k,data[k].get('size',data[k].get('error')),len(data),'/',len(URL),round(time.monotonic()-now,1),'seconds',flush=True)
