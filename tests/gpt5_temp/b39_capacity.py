"""Read the center's disk counters for the pending B39 registration."""
import argparse
import json
from pathlib import Path
import sys
from urllib.request import Request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, save

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "tests/gpt5/result/color_b39_draft_dose_v1/center-storage.json")
    args = parser.parse_args()
    client = Client(token_file=args.token_file)
    endpoint = "/api/admin/data/overview"
    request = Request(client.base + endpoint, headers=client.auth)
    with client.http.open(request, timeout=90) as response:
        storage = json.load(response)["storage"]
    counters = {"disk": storage["disk"], "computed_at": storage["computed_at"], "endpoint": endpoint}
    save(args.output, counters)
    print(json.dumps(counters))
