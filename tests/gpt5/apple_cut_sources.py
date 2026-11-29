"""Acquire the authors' public tables for the registered non-model study."""
from pathlib import Path
import sys
import apple_flesh_fetch as http
D=Path(__file__).resolve().parents[2]/'tests/gpt5/result/apple_cut_time_v1'
TMP=D/'review-temp'
http.D,http.TMP=D,TMP
URLS={
    'miranda-author':'https://academica-e.unavarra.es/server/api/core/bitstreams/bd51d72f-c89c-41bb-9621-708d544cbd55/content',
    'spain-xml':'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12479310/fullTextXML',
    'spain-supp':'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12479310/supplementaryFiles',
    'italy-xml':'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7831482/fullTextXML',
    'china-article':'https://academic.oup.com/ijfst/article/57/4/2257/7807795'}
if __name__=='__main__':
    if len(sys.argv)==3:
        http.fetch(sys.argv[1],sys.argv[2],limit=12*2**20)
    else:
        for key,url in URLS.items():
            http.fetch(key,url,limit=12*2**20)
