"""Read only workbook metadata and source columns, allowing nested XLSX in a ZIP."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from bird_multisource_inventory import D, local, read, save
from bird_spectrum_rows import strings, sheets, rows

def workbooks(path):
    with ZipFile(path) as outer:
        if 'xl/workbook.xml' in outer.namelist():
            yield path.name, outer
            return
        for member in outer.infolist():
            if member.filename.startswith('__MACOSX/') or not member.filename.lower().endswith('.xlsx'):
                continue
            with ZipFile(BytesIO(outer.read(member))) as inner:
                yield member.filename, inner

def schema(path):
    info=[]
    for member,z in workbooks(path):
        ss=strings(z)
        for tab,part in sheets(z).items():
            it=rows(z,part,ss)
            for _ in range(10):
                line=next(it,None)
                if line is None:break
                n,fields=line
                if '400' in fields and '700' in fields:break
            else:fields=[]
            if line is None or '400' not in fields or '700' not in fields:
                info.append(dict(book=member,tab=tab,missing='No 400/700nm row in first ten rows'));continue
            cols=[i for i,h in enumerate(fields) if not h.strip().isdecimal() and h.strip()]
            examples=[]
            for _ in range(2):
                sample=next(it,None)
                if sample:examples.append({fields[i]:sample[1][i] for i in cols if len(sample[1])>i})
            info.append(dict(book=member,tab=tab,row=n,metadata=[fields[i] for i in cols],examples=examples))
    return info

if __name__=='__main__':
    files=read(D/'source-files.json')
    info={f['path']:schema(local(f)) for f in files}
    save(D/'schemas.json',info)
    for name,ds in info.items():
        for s in ds: print(Path(name).stem,s['tab'],s.get('metadata',s.get('missing')),flush=True)
