"""Verify local upstream provenance before controlled propagation."""
from p4667_base import B as OLD, P, ROOT, code, Q, G, read, write, check_write, sha, Tokenizer, Path, np, time, plants
B=P/'p4668'
layers=(20,28,34)
if __name__=='__main__':
    check_write(B,12<<30)
    B.mkdir(exist_ok=True)
    previous=OLD/'final.json'
    assert sha(previous)=='1776194f138bee9a869f76d9d2ba90328a6c02570cc11efeaa40fe920d5fbe48'
    hashes={**read(OLD/'source.json'),**read(previous)['files']}
    hashes[str(previous.relative_to(ROOT))]=sha(previous)
    for i,(path,digest) in enumerate(hashes.items(),1):
        if 'model-' in path or i%50==0:
            print(time.strftime('%T'),i,len(hashes),path,flush=True)
        assert sha(ROOT/path)==digest,path
    write(B/'source.json',hashes)
