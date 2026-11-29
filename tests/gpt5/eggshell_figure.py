"""Read original vector labels from Cassey et al., 2010, supplementary Figure S1."""
import json
import re
import sys
from pathlib import Path
import pdfplumber
from pypdf import PdfReader

def labels(path, include_colour):
    strings=[]
    def visitor(value, cm, tm, font, size):
        if value.strip():strings.append(value.strip())
    PdfReader(path).pages[0].extract_text(visitor_text=visitor)
    with pdfplumber.open(path) as pdf:
        chars=pdf.pages[0].chars
    flat=''.join(c['text'] for c in chars)
    rows={}
    for value in strings:
        if not re.fullmatch(r'[A-Z][a-z]+[.][a-z]+',value):continue
        name=value.replace('.',' ')
        if name in rows or flat.count(value)!=1:raise ValueError('Ambiguous figure label '+value)
        if not include_colour:
            rows[name]=None
            continue
        i=flat.index(value)
        colours={tuple(c['non_stroking_color']) for c in chars[i:i+len(value)]}
        if len(colours)!=1:raise ValueError('Inconsistent colour inside '+name)
        rgb=list(colours.pop())
        # Only RGB clearly dominated by red or blue is identifiable from the legend.
        peak=None
        if len(rgb)==3 and rgb[0]-max(rgb[1:])>.25:peak='long'
        if len(rgb)==3 and rgb[2]-max(rgb[:2])>.25:peak='medium'
        rows[name]=dict(vector_colour=rgb,peak=peak)
    return rows

if __name__=='__main__':
    print(json.dumps(labels(Path(sys.argv[1]), sys.argv[2]=='colour')))
