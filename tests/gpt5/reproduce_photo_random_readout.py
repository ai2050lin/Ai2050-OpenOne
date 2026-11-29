"""Supply the frozen runner's missing JSON logger import and verify all saved predictions."""
import json
import photo_colour_random_readout as frozen

def main():
    names=['conclusion.json','random-forecasts.npz','case_results.jsonl','draw-metrics.json']
    before={n:frozen.file_sha(frozen.D/n) for n in names}
    frozen.json=json
    frozen.analyse()
    after={n:frozen.file_sha(frozen.D/n) for n in names}
    assert before==after
    frozen.save(frozen.D/'reproduction.json',dict(files=after,original='Missing json import in terminal print after saving all four products.',verified=True))

if __name__=='__main__':main()
