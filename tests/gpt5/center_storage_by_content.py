"""Reconcile content categories and Goodfire overlap against the centre's file manifests."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile
from urllib.error import HTTPError
from urllib.request import Request

from center_retention_inventory import Center, HASH, ORIGIN, ROOT, checked_dir, save
from shared.dist_protocol.test_archive import canonical, file_sha

OUT = ROOT / "tests/gpt5/result"
BASE = OUT / "center-retention-20261130"
DEST = OUT / "center-storage-by-content-20261130"
DOCS = OUT / "qwen14_goodfire_parity"
PURE_FIELDS = {
    "routine-run-2x8r779o-1795728855034373400": r"source-values-B\d+-\d+\.npz",
    "routine-run-2agl8s1y-1795750047622315200": r"discovery-\d+-heads\.npz",
    "routine-run-tf2hnh4w-1795753578295228200": r"answer-residual-\d+-\d+\.npz",
    "routine-run-ss287sjf-1796043424863629100": r"vocab-\d+\.zip",
    "routine-run-ilxzq0n5-1795742577902563300": r"discovery-positions\.npz",
    "routine-run-2sm4bccw-1795741388031912900": r"discovery-positions\.npz",
    "b29-same-first-2b1ae15899d9bc2563": r"(prompt-cache|vocab-\d+)\.npz",
    "complete-forms-3b2886c302c4c40087": r"word-vocab-\d+\.npz",
    "fine-colour-88ec05a5cd800a317d": r"vocabulary-\d+\.npz",
    "flower-native-end-53e256319009c80fec": r"full-vocabulary-\d+\.npz",
}


def read(path):
    return json.loads(path.read_bytes())


def refs(doc):
    return set(HASH.findall(json.dumps(doc, ensure_ascii=False)))


def update_online_checks(client, dest):
    runs = read(dest / "archive.json")
    previous = read(BASE / "cold-visuals.private.json")
    with ThreadPoolExecutor(max_workers=4) as pool:
        def revisions(row):
            result = client.request("/api/test-archive/runs/" + row["id"] + "/revisions")
            return row["id"], result["items"]

        history = dict(pool.map(revisions, runs))

        def present(row):
            value = row["sha256"]
            req = Request(ORIGIN + "/api/test-archive/objects/" + value, headers={**client.auth, "Range":"bytes=0-0"})
            try:
                with client.http.open(req, timeout=45) as response:
                    if response.status == 206:
                        actual = response.headers.get("Content-Range")
                        return value, actual == f"bytes 0-0/{row['bytes']}"
                    return value, response.status == 200 and response.headers.get("Content-Length") == str(row["bytes"])
            except HTTPError as exc:
                if exc.code != 404:
                    raise
                return value, False

        objects = dict(pool.map(present, previous))
    lang = client.request("/api/lang/map", public=True)
    bench = client.request("/api/lang/bench/overview", public=True)
    lib = client.request("/api/research-library/artifacts?limit=1000", public=True)
    if lib["total"] != len(lib["artifacts"]):
        raise ValueError("Library needs more pages")
    save(dest / "online-checks.json", {"checked_utc":datetime.now(timezone.utc).isoformat(),
             "updated_run_ids_with_revisions":{k:v for k,v in history.items() if len(v)>1},
             "revision_counts":Counter(map(len,history.values())), "old_cold_objects_available":objects,
             "lang_manifest":lang["manifest"], "benchmark":{k:bench[k] for k in ("source","meta","legacy","results")},
             "library":[{k:a[k] for k in ("sha","bytes","kind")} for a in lib["artifacts"]]})
    print("Versions and object checks",len(history),Counter(map(len,history.values())),sum(objects.values()),flush=True)


def display_hashes(catalog):
    versions = {r["run"]:r["revision"] for r in catalog["goodfire14"]["runs"]}
    found = {}
    for path in sorted((OUT / "qwen14_goodfire_3d_display").glob("qwen14-goodfire-display-b*.tar.gz")):
        with tarfile.open(path,"r|gz") as tf:
            first = tf.next()
            assert first.name == "manifest.json"
            raw = tf.extractfile(first).read()
        manifest = json.loads(raw)
        assert hashlib.sha256(raw).hexdigest() == versions[manifest["run_id"]]
        for member in manifest["files"]:
            found.setdefault(member["sha256"], []).append({"run":manifest["run_id"],"name":member["path"],"size":member["bytes"]})
    return found


def category(files, external_ids):
    roles = {f["role"] for f in files}
    if "native_field" in roles:
        if all(re.fullmatch(PURE_FIELDS.get(f["run"], r"(?!)"), Path(f["name"]).name) for f in files):
            return "attention_residual_vocabulary"
        return "mixed_or_neuron_native"
    if roles == {"derived"} and all(Path(f["name"]).suffix.lower() in (".html",".js") for f in files):
        return "derived_visuals"
    if {f["run"] for f in files} <= external_ids:
        return "external_references"
    if roles <= {"questions","case_results","results"}:
        return "model_inputs_outputs"
    if roles <= {"script","protocol","log","reproducibility"}:
        return "method_and_audit"
    return "other_evidence_and_tables"


def analyze(dest):
    frozen_dist = BASE / "distributed.json"
    assert file_sha(dest / "distributed.json") == file_sha(frozen_dist), "Refresh distributed package details"
    assert file_sha(dest / "archive.json") == file_sha(BASE / "archive.json"), "Refresh run-derived protections"
    old_catalog = read(BASE / "public.json")
    catalog = read(dest / "public.json")
    for key in ("goodfire_records","goodfire_mlp","datapacks"):
        assert (next(t for t in old_catalog["catalog"]["types"] if t["type"] == key)["items"]
                == next(t for t in catalog["catalog"]["types"] if t["type"] == key)["items"])
    history = read(BASE / "goodfire-records.json")
    external_ids = {r["id"] for r in read(BASE / "other-research-data.json")["external_reference_runs"]}
    by_id = {r["id"]:r for r in read(dest / "archive.json")}
    objects = defaultdict(list)
    sizes = {}
    receipt_to_run = {}
    for rid,r in by_id.items():
        for key in ("manifest_sha","receipt_sha"):
            if r[key]:
                receipt_to_run[r[key]] = rid
        for f in r["file_refs"]:
            if f["availability"] == "uploaded":
                h = f["sha256"]
                assert h not in sizes or sizes[h] == f["size"]
                sizes[h] = f["size"]
                objects[h].append({"run":rid,"name":f["name"],"role":f["role"]})
    online = read(dest / "online-checks.json")
    display = display_hashes(catalog)
    project = read(DOCS / "round-02.json")
    gf = {rid for rid,r in by_id.items() if r["named_goodfire"]} | {project["analysis_run"]}
    gf |= {v["id"] for record in history for v in record["runs"] if v["id"] in by_id}
    ancestors = {project["source_run"]}
    while True:
        extra = {by_id[r]["source_run_id"] for r in gf | ancestors} & by_id.keys()
        if extra <= ancestors | gf:
            break
        ancestors |= extra - gf
    explicit = set(display)
    explicit |= refs(history)
    for rid in gf:
        explicit.update(by_id[rid]["plan_hash_refs"])
    for f in ("source-inventory.json","historical-fields.private.json","b39-flower-discovery-v1/protocol.json"):
        explicit.update(refs(read(DOCS / f)))
    # Hashes that point to an entire receipt identify an additional possible dependency.
    suspect_parents = {receipt_to_run[h] for h in explicit if h in receipt_to_run} - gf - ancestors
    previous_review = read(BASE / "retention-review.json")
    previously_protected = set(previous_review["direct_protection_and_named_dependency_runs"])
    all_plan_refs = {h for r in by_id.values() for h in r["plan_hash_refs"]}
    library = {a["sha"]:a["bytes"] for a in online["library"]}
    revised = set(online["updated_run_ids_with_revisions"])
    current_refs, sums, shared_rows, hold_rows, cold = [], defaultdict(Counter), [], [], []
    cold_prev = {r["sha256"]:r for r in read(BASE / "cold-visuals.private.json")}
    for h, occurrences in objects.items():
        size = sizes[h]
        k = category(occurrences,external_ids)
        ids = {f["run"] for f in occurrences}
        if ids <= gf and not (h in display or h in library):
            group = "goodfire_only"
        elif ids & gf or ids & ancestors or h in explicit:
            group = "shared_with_goodfire"
        elif ids & (previously_protected | suspect_parents) or h in all_plan_refs or h in library:
            group = "other_protected"
        else:
            group = "no_dependency_found"
        sums[k][group] += size
        sums[k][group + "_objects"] += 1
        row = {"sha256":h,"bytes":size,"category":k,"group":group,"archive_references":occurrences}
        current_refs.append(row)
        if group == "shared_with_goodfire":
            basis = "identical_object_or_explicit_hash" if (ids & gf or h in explicit) else "verified_parent_archive"
            shared_rows.append({**row,"goodfire_archive_runs":sorted(ids & gf),"goodfire_confirmed_parent_runs":sorted(ids & ancestors),
                                   "goodfire_explicit_hash":h in explicit,"display_references":display.get(h,[]),"basis":basis})
        if group == "other_protected" and h in cold_prev:
            hold_rows.append(row)
        if (k == "derived_visuals" and group == "no_dependency_found" and h in cold_prev
                and online["old_cold_objects_available"].get(h) and file_sha(Path(cold_prev[h]["local_verified_copy"])) == h):
            cold.append({**row,"verified_local_copy":cold_prev[h]["local_verified_copy"],
                         "current_owner_runs_with_older_revisions":sorted(ids & revised)})
    dist = read(dest / "distributed.json")
    distributed_members = {r["sha"]:r for r in read(BASE / "distributed-files.json")}
    protected = {r["sha256"] for r in shared_rows} | explicit | {h for h,items in objects.items() if any(f["run"] in gf for f in items)}
    independent_packages, shared_packages, neuron_packages = [], [], []
    for r in dist:
        if r["source"] != "result":
            continue
        member = distributed_members[r["sha"]]
        assert member["present"]
        matches = [f for f in member["files"] if f["sha256"] in protected]
        if "GOODFIRE" in r["subject"] or r["sha"] in protected or matches:
            shared_packages.append({**r,"identical_members":matches})
        elif not r["subject"].startswith(("TG-","TM-04")):
            neuron_packages.append(r)
        else:
            independent_packages.append(r)
    dist_members = Counter()
    for r in independent_packages:
        for f in distributed_members[r["sha"]]["files"]:
            dist_members[f["path"]] += f["size"]
    language_root = ROOT / "shared/dist_protocol/lang_map"
    language_files = online["lang_manifest"]["files"]
    assert all(file_sha(language_root/n) == h for n,h in language_files.items())
    bench = online["benchmark"]
    benchmark_dir = ROOT / "data/lang_bench"
    verified_bench_local = next((n for n in ("meta.v3.json","meta.json") if read(benchmark_dir / n) == bench["meta"]), None)
    older = read(benchmark_dir / "results.json")
    benchmark_stats = {
        "source":bench["source"], "public_metadata_json_payload_bytes":len(canonical(bench["meta"])),
        "public_legacy_summary_json_payload_bytes":len(canonical(bench["legacy"])),
        "matching_local_metadata_file_bytes":(benchmark_dir / verified_bench_local).stat().st_size if verified_bench_local else None,
        "local_legacy_visible_fields_match":bool(bench["legacy"] and all(older.get(k) == v for k,v in bench["legacy"].items())),
    }
    summary = {"schema":"center_storage_by_content.v1","category_totals":sums,"private_archive_objects":len(sizes),
               "private_archive_bytes":sum(sizes.values()),"goodfire_direct_runs":sorted(gf),"goodfire_formal_parent_runs":sorted(ancestors),
               "additional_protected_receipt_runs":sorted(suspect_parents),"goodfire_confirmed_overlap_bytes":sum(r["bytes"] for r in shared_rows),
               "goodfire_confirmed_overlap_objects":len(shared_rows),"distributed_packages":len(independent_packages),
               "goodfire_exact_hash_bytes":sum(r["bytes"] for r in shared_rows if r["basis"] == "identical_object_or_explicit_hash"),
               "goodfire_exact_hash_objects":sum(r["basis"] == "identical_object_or_explicit_hash" for r in shared_rows),
               "distributed_package_bytes":sum(r["bytes"] for r in independent_packages),"distributed_member_logical_bytes":dist_members,
               "distributed_trial_packages":sum(r["subject"].endswith("-P") for r in independent_packages),
               "distributed_trial_bytes":sum(r["bytes"] for r in independent_packages if r["subject"].endswith("-P")),
               "distributed_shared_package_bytes":sum(r["bytes"] for r in shared_packages),"distributed_shared_package_objects":len(shared_packages),
               "distributed_separate_native_objects":neuron_packages,"published_library_bytes":sum(library.values()),
               "published_library_hashes_in_goodfire_refs":sum(library[h] for h in library.keys() & protected),
               "language_hashed_release_members_bytes":sum((language_root / n).stat().st_size for n in language_files),
               "benchmark":benchmark_stats,"old_manifest_revisions":online["updated_run_ids_with_revisions"],
               "cold_candidates":len(cold),"cold_candidate_bytes":sum(r["bytes"] for r in cold),
               "cold_candidates_with_revised_owner":sum(bool(r["current_owner_runs_with_older_revisions"]) for r in cold),
               "cold_candidate_bytes_with_revised_owner":sum(r["bytes"] for r in cold if r["current_owner_runs_with_older_revisions"]),
               "immediately_disposable_verified_bytes":0}
    assert sum(sum(v for k,v in c.items() if not k.endswith("_objects")) for c in sums.values()) == sum(sizes.values())
    assert all(r["sha256"] not in protected for r in cold)
    assert protected.isdisjoint(r["sha"] for r in independent_packages)
    save(dest / "summary.json",summary)
    save(dest / "private-objects.json", sorted(current_refs,key=lambda r:-r["bytes"]))
    save(dest / "goodfire-shared.private.json",{"private_objects":sorted(shared_rows,key=lambda r:-r["bytes"]),
         "distributed_packages":shared_packages,"separate_display_hash_matches":[{"sha256":h,"display":display[h]}
         for h in sorted(display.keys() & (objects.keys() | {f["sha256"] for r in distributed_members.values() for f in r["files"]}))]})
    save(dest / "cold-files.private.json",sorted(cold,key=lambda r:-r["bytes"]))
    save(dest / "held-former-candidates.private.json",hold_rows)
    print(json.dumps({k:v for k,v in summary.items() if k in ("category_totals","goodfire_confirmed_overlap_bytes","distributed_shared_package_bytes","cold_candidates","cold_candidate_bytes","benchmark")},ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    checked_dir(DEST,32*1024**2,operation="按内容盘点中心归档")
    if args.token_file:
        update_online_checks(Center(ORIGIN,args.token_file),DEST)
    analyze(DEST)
