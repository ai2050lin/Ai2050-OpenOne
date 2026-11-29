"""Read the original values and headers from the pinned OOXML workbook without Excel."""
from pathlib import PurePosixPath
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile
from bird_spectra_pilot import D

NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
def sheets(z):
    book=ET.fromstring(z.read('xl/workbook.xml'))
    loc={r.attrib['Id']:r.attrib['Target'] for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
    return {s.attrib['name']:(loc[s.attrib[REL+'id']].lstrip('/') if loc[s.attrib[REL+'id']].startswith('/') else 'xl/'+loc[s.attrib[REL+'id']]) for s in book.iter(NS+'sheet')}
def strings(z):
    if 'xl/sharedStrings.xml' not in z.namelist():return []
    root=ET.fromstring(z.read('xl/sharedStrings.xml'));return [''.join(t.text or '' for t in si.iter(NS+'t')) for si in root]
def column(tag):
    letters=re.match('[A-Z]+',tag)[0];v=0
    for ch in letters:v=v*26+ord(ch)-64
    return v-1
def rows(z,file,shared):
    with z.open(file) as stream:
        for _,row in ET.iterparse(stream,events=('end',)):
            if row.tag!=NS+'row':continue
            r=[]
            for c in row.findall(NS+'c'):
                pos=column(c.attrib['r']);t=c.get('t');value=c.findtext(NS+'v','')
                if t=='s' and value:value=shared[int(value)]
                elif t=='inlineStr':value=''.join(s.text or '' for s in c.iter(NS+'t'))
                r.extend(['']*max(0,pos+1-len(r)));r[pos]=value
            yield int(row.attrib['r']),r
            row.clear()
if __name__=='__main__':
    with ZipFile(next(D.glob('*.xlsx'))) as z:
        ss=strings(z)
        for name,file in sheets(z).items():
            print(name,file);r=iter(rows(z,file,ss))
            for _,vals in zip(range(2),r):
                n,data=vals;print(n,len(data),data[:32] if n==1 else data[:16],data[-4:] if n==1 else '')
