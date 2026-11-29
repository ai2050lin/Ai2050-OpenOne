"""Resume a successfully executed B39 run by its existing center ID without rerunning it."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import digest

parser = argparse.ArgumentParser()
parser.add_argument("review", type=Path)
parser.add_argument("--token-file", type=Path, required=True)
parser.add_argument("--status", choices=("completed","failed"), default="completed")
args = parser.parse_args()
review = json.loads(args.review.read_bytes())
path = Path(review["scratch"]).resolve(strict=True)
plan = json.loads((path / "protocol.json").read_bytes())
summary = json.loads((path / "conclusion.json").read_bytes())
finished = review["returncode"] == 0 and summary.get("state") == "completed"
if ((args.status == "completed" and not finished) or (args.status == "failed" and review["returncode"] == 0)
        or review["archive_state"] != "pending_upload"
        or plan["analysis"]["method_version"] != "color-b39-boundary.v1"
        or summary["run_id"] != review["server_run_id"]):
    raise ValueError("B39 execution evidence does not match the requested archive status")
client = Client(token_file=args.token_file)
message = summary if finished else {"state":"failed","returncode":review["returncode"],
                                   "last_checkpoint":summary["state"],"details":"output.log"}
receipt = client.submit(review["server_run_id"], path / "archive-files.json", args.status,
                        json.dumps(message, ensure_ascii=False))
if receipt["plan_sha256"] != digest(plan) or not receipt["readback_verified"]:
    raise ValueError("Center receipt differs from the local plan")
save(args.review.parent / "server-receipt.json", receipt)
review.update(archive_state=receipt["archive_state"], status="finished" if finished else "failed")
review.pop("archive_error", None)
save(args.review, review)
print(review["server_run_id"], receipt["archive_state"], receipt["receipt_sha256"])
