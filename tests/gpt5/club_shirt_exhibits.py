"""Resolve original lot pictures and official home-shirt illustrations for visual review."""
from io import BytesIO
from pathlib import Path
import json
import sys

from club_shirt_source_read import OUT, CACHE, fetch, read, save, sha
from PIL import Image,ImageDraw,ImageOps

def catalogue():
    images=read(OUT/'image-sources.json')
    for key,index in [('fior_lot',0),('fior_lot2',0),('chie_lot',0),('villar_lot',26),('sam_lotb',0),('emp_adj',0),('fior_sponsor',0),('sam_match',0)]:
        images[key]=read(CACHE/(key+'.json'))['images'][index]['url']
    images['villar_front']=read(CACHE/'villar_lot.json')['images'][27]['url']
    for key in ('nantes_league','nantes_league2','nantes_league3','nantes_evangelista','nantes_pallois','nantes_krhin','nantes_mance'):
        photos=read(CACHE/(key+'.json'))['images']
        original=next((p for p in photos if 'face' in p['url'].lower() and 'wp-content/uploads' in p['url']),None)
        if original:images[key]=original['url']
    save(OUT/'image-sources.json',images)

def books():
    import pypdfium2
    source=read(OUT.parent/'club_home_shirt_identity_v1/kit-sources.json')
    result={}
    for key in ('en18_publisher','en19'):
        item=source[key];b,_=fetch(item['url'],24*2**20)
        assert sha(b)==item['sha256']
        doc=pypdfium2.PdfDocument(b)
        page=doc[8]
        im=page.render(scale=2.2).to_pil().convert('RGB')
        # Page 9 has three neighbouring outfield kits; retain Home column and its caption.
        region=(int(28*2.2),int(375*2.2),int(152*2.2),int(554*2.2))
        im.crop(region).save(CACHE/(key+'.jpg'),quality=94)
        result[key]=dict(pdf_sha256=item['sha256'],url=item['url'],page=9,region=region,scale=2.2,club='Arsenal')
        page.close();doc.close()
    save(OUT/'handbook-images.json',result)

def sheet(keys):
    panel=Image.new('RGB',(320*3,290*((len(keys)+2)//3)),'white')
    draw=ImageDraw.Draw(panel)
    for i,k in enumerate(keys):
        im=Image.open(CACHE/(k+'.jpg')).convert('RGB');im.thumbnail((312,258))
        x=(i%3)*320;y=(i//3)*290
        panel.paste(im,(x+(320-im.width)//2,y));draw.text((x+8,y+262),k,fill='black')
    panel.save(CACHE/'review-grid.jpg',quality=90)

if __name__=='__main__':
    if sys.argv[1]=='books':books()
    elif sys.argv[1]=='catalogue':catalogue()
    elif sys.argv[1]=='sheet':sheet(sys.argv[2:])
