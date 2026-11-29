"""Extract the paper's complete stimulus table without hand-correcting individual rows."""
from pathlib import Path
import csv
import hashlib
import json
import re
from pypdf import PdfReader

D=Path(__file__).resolve().parent/'result/chip_spectrum_naming_v1'
def main():
    pdf=D/'source/gibson2017color.pdf'
    papers={};flags={};pages={}
    pattern=r'^\s*([A-H](?:[1-9]|1[0-9]|20))\s+((?:10|5)[RYGBP]+[0-9.]+/\d+)\s+([B-I]\d+)\s+(TRUE|FALSE)\s+TRUE\s+(?:TRUE|FALSE)\s+(?:TRUE|FALSE)(?:\s|$)'
    for i,page in enumerate(PdfReader(pdf).pages):
        text=page.extract_text(extraction_mode='layout')
        for loc,code,wcs,in_use in re.findall(pattern,text,re.M):
            assert loc not in papers;papers[loc]=code;flags[loc]=in_use=='TRUE';pages[loc]=i+1
    assert len(papers)==160 and sum(flags.values())==80,(len(papers),sum(flags.values()))
    with (D/'source/Munsell_WCS_codes.csv').open(encoding='utf-8-sig',newline='') as f:
        repo={r['Our code']:r['OtHer code'].strip() for r in csv.DictReader(f)}
    dif={c:dict(paper=p,repository=repo[c],page=pages[c],in_experiment=flags[c]) for c,p in papers.items() if repo[c]!=p}
    data=dict(source='https://tedlab.mit.edu/tedlab_website/researchpapers/gibson2017color.pdf',sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),table='S2',all_designations=len(papers),verified_paper_material={c:v for c,v in papers.items() if flags[c]},differences=dif,rule='Retain the frozen repository-only result. Recalculate all outcomes once for sources in exact agreement, and once for all exact identifiers from the published table. No interpolation.',human_light='D50 viewing booth (2017 section Color-Naming Munsell Chips)',human_finish='Glossy Collection, section 2.2 of follow-up paper on same cohort. Same physical copy or production batch undocumented.',finish_evidence='https://pmc.ncbi.nlm.nih.gov/articles/PMC6939132/')
    (D/'specification-audit.json').write_text(json.dumps(data,ensure_ascii=False,sort_keys=True),encoding='utf8')
    print(dif)
if __name__=='__main__':main()
