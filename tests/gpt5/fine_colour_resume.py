"""Resume the sealed readout with the Path type required by the hash utility."""
from pathlib import Path
from fine_colour_history import D, file_sha, read, save
from fine_colour_transfer import run
import fine_colour_readout

if __name__ == '__main__':
    trace = D / 'capture-retry.json'
    if not trace.exists():
        assert not (D / 'capture.json').exists()
        files = sorted(D.glob('vocabulary-*.npz')) + [D / 'token-values.jsonl']
        assert len(files) == 21
        save(trace, dict(reason="file_sha(__file__) received str instead of pathlib.Path while constructing capture metadata after the last batch", before={p.name:file_sha(p) for p in files}))
    fine_colour_readout.file_sha = lambda path: file_sha(Path(path))
    run()
    assert all(file_sha(D/n)==v for n,v in read(trace)['before'].items())
    print('Confirmed all reconstructed arrays and token values match the initial run.', flush=True)
