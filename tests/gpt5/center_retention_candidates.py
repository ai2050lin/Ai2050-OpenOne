"""Derive a non-destructive cooling shortlist from an inventory and byte-checked local copies."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import os
import time

from center_retention_inventory import ROOT, HASH, checked_dir, save
from shared.dist_protocol.test_archive import file_sha


def load(path):
    return json.loads(path.read_bytes())


def scan(dest):
    checked_dir(dest, 16 * 1024**2, operation="保留清单与本地副本核验")
    runs = {r["id"]: r for r in load(dest / "archive.json")}
    archive_roles = defaultdict(set)
    owners = defaultdict(set)
    size = {}
    names = defaultdict(set)
    manifest_owner = {}
    for rid, row in runs.items():
        for key in ("manifest_sha", "receipt_sha"):
            if row[key]:
                manifest_owner[row[key]] = rid
        for f in row["file_refs"]:
            if f["availability"] != "uploaded":
                continue
            h = f["sha256"]
            assert h not in size or size[h] == f["size"]
            size[h] = f["size"]
            owners[h].add(rid)
            archive_roles[h].add(f["role"])
            names[h].add(f["name"])
    historical = load(dest / "goodfire-records.json")
    bound_hashes = set(HASH.findall(json.dumps(historical)))
    public_shas = {f["sha"] for f in load(dest / "library-artifacts.json")}
    history_ids = {v["id"] for r in historical for v in r["runs"]}
    pub = load(dest / "public.json")
    public_ids = {i["run"] for t in pub["catalog"]["types"] if t["type"] in ("workspace","goodfire_mlp") for i in t["items"] if i.get("run")}
    parity = ROOT / "tests/gpt5/result/qwen14_goodfire_parity"
    for file in ["source-inventory.json", "historical-fields.private.json", "b39-flower-discovery-v1/protocol.json",
                 "round-01.json", "round-02.json"]:
        bound_hashes.update(HASH.findall((parity / file).read_text(encoding="utf8")))
    # Documented fallback acquisitions and all-layer research capture used by a later readout.
    fallback = load(parity / "round-02.json")
    keep = {fallback["analysis_run"], fallback["source_run"], *fallback["next_sources"]["same_layer_other_discovery"],
            "routine-run-9jg1m0eb-1795087240752501800"}
    keep.update((public_ids | history_ids) & runs.keys())
    keep.update(r["id"] for r in runs.values() if r["mentions_goodfire"] or r["state"] == "running"
                or r["id"].startswith(("c022-", "q14-u16269-", "q14-16269-")))
    while True:
        # Keep registered downstream reanalyses of retained parents online as well.
        extra = {r["id"] for r in runs.values() if r["source_run_id"] in keep}
        for rid in keep:
            r = runs[rid]
            extra.update(r["plan_run_refs"])
            extra.update(manifest_owner[h] for h in r["plan_hash_refs"] if h in manifest_owner)
            if r["source_run_id"] in runs:
                extra.add(r["source_run_id"])
        if extra <= keep:
            break
        keep |= extra
    for r in runs.values():
        # Any file explicitly referenced in any current research plan stays online.
        bound_hashes.update(r["plan_hash_refs"])
    visual = {h for h in size if archive_roles[h] == {"derived"} and all(Path(n).suffix.lower() in (".html",".js") for n in names[h])}
    protected_hashes = bound_hashes | public_shas
    eligible = {h for h in visual if owners[h].isdisjoint(keep) and h not in protected_hashes}
    distributed = [r for r in load(dest / "distributed.json") if r["source"] == "result"]
    bysha = {r["sha"]:r for r in load(dest / "distributed-files.json")}
    publicpacks = next(t["items"] for t in pub["catalog"]["types"] if t["type"] == "datapacks")
    pilot = [r for r in distributed if r["subject"].endswith("-P") and r["kind"] == "real"]
    assert all(bysha[r["sha"]]["present"] for r in distributed)
    local = {}
    by_size = defaultdict(set)
    for h in eligible:
        by_size[size[h]].add(h)
    for r in pilot:
        by_size[r["bytes"]].add(r["sha"])
    # Enumerate only research result and distribution stores. No C: scan or raw example reads.
    roots = [ROOT / "tests/gpt5/result", ROOT / "tests/glm5/result", ROOT / "tempdata",
             Path("D:/ai2050_native"), Path("D:/AI2050/_cleanup_backup")]
    start = last = time.monotonic()
    for root in roots:
        if not root.is_dir():
            continue
        print("Checking local copies", root, flush=True)
        for parent, _, files in os.walk(root):
            if time.monotonic() - last > 45:
                last = time.monotonic()
                print(f"{len(local)}/{len(eligible)+len(pilot)} candidate copies, elapsed {last-start:.0f}s; walking {root}", flush=True)
            for n in files:
                f = Path(parent) / n
                try:
                    bytes_ = f.stat().st_size
                    if bytes_ in by_size and by_size[bytes_] - local.keys():
                        h = file_sha(f)
                        if h in by_size[bytes_]:
                            local[h] = f.as_posix()
                except OSError:
                    continue
    short = [{"sha256":h, "bytes":size[h], "names":sorted(names[h]), "runs":sorted(owners[h]),
              "local_verified_copy":local.get(h), "decision":"cold-target-review" if h in local else "keep-until-backup"}
             for h in sorted(eligible,key=lambda h:(-size[h],h))]
    associated_packs = {r["id"].removeprefix("tm:") for r in publicpacks if r["id"].startswith("tm:")}
    pilots = [{"sha256":r["sha"],"bytes":r["bytes"],"template":r["subject"],"model":r["model"],"audit":r["status"],
               "local_verified_copy":local.get(r["sha"]), "current_public_pack_for_template":r["subject"] in associated_packs,
               "decision":"retain core research records; consider physical cold migration of intact bundle only"}
              for r in sorted(pilot,key=lambda x:-x["bytes"])]
    present = lambda r: r["availability"] == "uploaded"
    top_runs = []
    for rid, r in runs.items():
        objects = {a["sha256"] for a in r["file_refs"] if present(a)}
        top_runs.append({"id":rid, "title":r["title"], "state":r["state"], "archive_state":r["archive_state"],
                         "manifest_bytes":sum(size[h] for h in objects),
                         "unique_to_current_run_bytes":sum(size[h] for h in objects if owners[h]=={rid}),
                         "within_keep_set":rid in keep})
    summary = {"schema":"center_retention_review.v1","current_receipt_unique_bytes":sum(size.values()),
               "objects":len(size),"manifest_uploaded_entries":sum(sum(map(present,r["file_refs"])) for r in runs.values()),
               "logical_bytes":sum(a["size"] for r in runs.values() for a in r["file_refs"] if present(a)),
               "exclusive_role_bytes":{role:sum(size[h] for h in size if archive_roles[h]=={role})
                                       for role in sorted(set.union(*archive_roles.values()))},
               "direct_protection_and_named_dependency_runs":sorted(keep),
               "visual_total_bytes":sum(size[h] for h in visual),"visual_total_objects":len(visual),
               "cold_visual_bytes":sum(r["bytes"] for r in short if r["local_verified_copy"]),
               "cold_visual_objects":sum(bool(r["local_verified_copy"]) for r in short),
               "unverified_visual_bytes":sum(r["bytes"] for r in short if not r["local_verified_copy"]),
               "excluded_visual_bytes":sum(size[h] for h in visual-eligible),
               "pilot_total_bytes":sum(r["bytes"] for r in pilots),
               "pilot_local_exact_copy_bytes":sum(r["bytes"] for r in pilots if r["local_verified_copy"]),
               "pilot_bytes_on_current_template_pack":sum(r["bytes"] for r in pilots if r["current_public_pack_for_template"]),
               "server_deletion_authorized":False,"immediately_verified_disposable_bytes":0,
               "candidate_semantics":"Not an unlink list. Local data match current uploaded hashes. Historical receipts, external links, backup device independence and remote filesystem accounting need review before retiring or moving online objects."}
    save(dest / "retention-review.json", summary)
    save(dest / "cold-visuals.private.json", short)
    save(dest / "pilot-bundles.private.json", pilots)
    save(dest / "runs-by-size.json", sorted(top_runs, key=lambda r:-r["manifest_bytes"]))
    print(json.dumps({k:v for k,v in summary.items() if k not in ("direct_protection_and_named_dependency_runs","candidate_semantics")},ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    scan(parser.parse_args().directory)
