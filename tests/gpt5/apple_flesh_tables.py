"""Use the controls offered by the public source pages; no private API."""
from urllib.parse import urlencode,urljoin
from lxml import html
from apple_flesh_fetch import TMP,D,US,UK,fetch,read,save,utc
import re,sys

def page(k):return html.fromstring((TMP/(k+'.bin')).read_bytes())
def clean(x):return ' '.join(x.text_content().split())
def official_download():
    p=page('us-descriptor')
    codes={}
    for row in p.xpath('//table//tr'):
        cells=row.xpath('td')
        if len(cells)!=3 or not re.fullmatch(r'\d\+\d',clean(cells[0])):continue
        link=cells[2].xpath('a/@href')[0]
        codes[clean(cells[0])]=dict(definition=clean(cells[1]),count=int(clean(cells[2])),url=urljoin(US,link))
    save(D/'us-codebook.json',codes)
    f=p.xpath('//form')[0];b=next(b for b in f.xpath('.//button') if 'Download list of accessions evaluated for this trait' in clean(b))
    event=re.search(r"__doPostBack\('([^']+)'",b.get('onclick'))[1]
    fields={i.get('name'):i.get('value','') for i in f.xpath('.//input[@type="hidden"]') if i.get('name')}
    fields.update(__EVENTTARGET=event,__EVENTARGUMENT='')
    fetch('us-export',urljoin(US,f.get('action')),urlencode(fields).encode())
    fetch('uk-search',urljoin(UK,'search.php'))
    fetch('uk-descriptors',urljoin(UK,'search_descriptors.php?fruit=apple'))
if __name__=='__main__':official_download()
