"""Bind the user's C022 approval to exact bytes and package the registry additions."""

import hashlib
import io
import tarfile
from datetime import datetime
from zoneinfo import ZoneInfo

from prepare_fleet_work_unit_approval import (
    OUT, RESUBMISSION, RO, ROOT, SNAPSHOT, TOKENIZER, checked_dir, digest, read, save, sha, validate,
)
from deploy.distributed_service import _canonical_design_sha
from deploy.storage_policy import pack_target, staging_file
from shared.dist_protocol.test_archive import validate_plan


LOCKBOX_HASH = "6b4582161f2f669f268240b660de2534c28b817dd736668a19ebce5ba3f3fc91"
APPROVED = (
    ("goodfire", "EXP-C022-WP01-001", 1, 0.25, "f688bc2b653d75229e7a62f98e7134d00ca03171a5b4645b07cb5a2bba355fdd"),
    ("colour-memory", "EXP-C022-WP02-001", 8, 2.0, "086d88da9b511282e105970abcb948b628d691515628d1fd14523fa7de2657e0"),
)


def locked_materials():
    directory = OUT / "lockbox-revision-v3"
    manifest = directory / "delivery-manifest.json"
    if sha(manifest) != LOCKBOX_HASH:
        raise ValueError("私有材料交审清单已变更")
    files = read(manifest)["sha256"]
    if any(sha(directory / name) != expected for name, expected in files.items()):
        raise ValueError("私有材料交审文件哈希失配")
    result = {}
    for lane, *_ in APPROVED:
        name = lane + ".items.json"
        intake = read(directory / (lane + ".intake.json"))
        family_count = len({item["family_id"] for item in read(directory / name)})
        if family_count != 48 or intake["material_file_sha256"] != files[name]:
            raise ValueError("批准的锁箱家族数或材料哈希失配")
        result[lane] = {"family_count": family_count, "materials_sha256": files[name]}
    return result


def prepare_lane(staged, lane, contract_id, count, hours, draft_sha, frozen_at):
    draft = RESUBMISSION / lane
    draft_contract = draft / (contract_id + ".json")
    source = read(draft / "source-manifest.json")
    if (sha(draft_contract) != draft_sha or source["canonical_contract_bytes_sha256"] != draft_sha
            or source["intended_materials"] != "discovery"):
        raise ValueError("定版输入与交审批件不同")
    for name, source_sha in source["source_sha256"].items():
        path = (ROOT / name).resolve(strict=True)
        if not path.is_relative_to(ROOT) or sha(path) != source_sha:
            raise ValueError(f"冻结源材料或代码哈希不符：{name}")
    contract = read(draft_contract)
    expected_worlds = 1 if lane == "goodfire" else 4
    if (contract["experiment_id"] != contract_id or contract["data_contract"]["discovery"]["worlds"] != expected_worlds
            or contract["scope"]["models"] != ["Qwen3-14B"] or contract["scope"]["precision"] != ["bf16"]
            or contract["budget"]["max_gpu_hours"] != hours or contract["budget"]["max_runs"] != 1):
        raise ValueError("签准的模型、发现范围或预算不一致")
    contract["status"] = "ready"
    contract["frozen_artifacts"]["readiness"] = "run_ready"
    validate(contract, "experiment_contract.schema.json")
    row = read(draft / "contract-index.draft.json")
    approved_file = staged / row["path"]
    save(approved_file, contract)
    ready_sha = sha(approved_file)
    row.update(status="ready", previous_status="preregistered", contract_sha256=ready_sha,
               frozen_at=frozen_at, run_ready=True)
    unit = read(draft / "distributed-work-unit.draft.json")
    template = read(draft / "template-registration.draft.json")
    corpus = template["corpus"]
    if (unit["contract_id"] != contract_id or unit["split_id"] != "discovery"
            or unit["model_snapshot_id"] != SNAPSHOT or unit["tokenizer_sha256"] != TOKENIZER
            or unit["precision"] != "bf16" or unit["resource_request"]["gpu_hours"] != hours
            or corpus["source_sha256"] != source["source_sha256"] or len(corpus["open_case_ids"]) != count
            or hashlib.sha256(template["runner"].encode()).hexdigest() not in source["source_sha256"].values()):
        raise ValueError("适配器绑定与签准的发现题版本不同")
    unit["contract_sha256"] = ready_sha
    validate(unit, "distributed_work_unit.v1.schema.json")
    template["research_adapter"]["contract_sha256"] = ready_sha
    validate(template["research_adapter"], "research_adapter.v1.schema.json")
    design = _canonical_design_sha(template["tm_id"], template["version"], corpus, template["runner"],
                                   template["research_adapter"])
    save(staged / lane / "distributed-work-unit.json", unit)
    save(staged / lane / "template-registration.json", template)
    plan = read(draft / "archive-plan.draft.json")
    plan["analysis"]["selection"]["contract_sha256"] = ready_sha
    plan["analysis"]["selection"]["template_design_sha"] = design
    plan["dataset"]["revision"] = "c022-approved-discovery-v1"
    validate_plan(plan)
    save(staged / lane / "archive-plan.pending-node.json", plan)
    filename = "new-gpu-proposal" if lane == "goodfire" else "old-proposal-supplement"
    proposal = read(draft / (filename + ".draft.json"))
    if lane == "goodfire":
        proposal["spec"]["work_unit"] = unit
    else:
        proposal.update(work_unit_assets_reviewed_open=True, work_unit=unit)
    save(staged / lane / (filename + ".json"), proposal)
    paths = {
        "contract": approved_file, "schema": RO / row["schema_path"],
        "work_unit_schema": RO / "schemas/distributed_work_unit.v1.schema.json",
        "adapter": staged / lane / "template-registration.json",
        **{f"source_{i}": ROOT / name for i, name in enumerate(source["source_sha256"], 1)},
    }
    save(staged / row["manifest_path"], {
        "manifest_version": "1.0.0", "contract_id": contract_id, "frozen_at": frozen_at, "readiness": "run_ready",
        "files": [{"role": role, "path": path.relative_to(ROOT).as_posix(), "sha256": sha(path),
                   "size_bytes": path.stat().st_size} for role, path in paths.items()],
    })
    return row, {"contract_id": contract_id, "approved_draft_sha256": draft_sha, "canonical_sha256": ready_sha,
                 "source_manifest_sha256": sha(draft / "source-manifest.json"), "template_design_sha256": design,
                 "discovery_count": count, "run_limit": 1, "max_gpu_hours": hours}


def main():
    staged = checked_dir(OUT / "c022-authorized", 2 * 1024**2, operation="C022 签准材料")
    decision = staged / "approval-decision.private.json"
    frozen_at = (read(decision)["recorded_at"] if decision.exists()
                 else datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds"))
    materials = locked_materials()
    pairs = [prepare_lane(staged, *entry, frozen_at) for entry in APPROVED]
    approvals = {
        "recorded_at": frozen_at, "approval_source": "当前对话中的研究者明确批准",
        "precision": "bf16", "model_snapshot": SNAPSHOT, "tokenizer_sha256": TOKENIZER,
        "node_scope": "trusted_only", "execution_mode": "serial",
        "contracts": [record for _, record in pairs],
        "private_lockbox_materials": materials, "private_lockbox_delivery_manifest_sha256": LOCKBOX_HASH,
        "private_capture_approved": False, "external_participation_approved_to_open_now": False,
    }
    if decision.exists() and read(decision) != approvals:
        raise ValueError("已有不同的审批决定")
    save(decision, approvals)
    campaign = read(RESUBMISSION / "campaign.draft.json")
    campaign.update(status="ready", budget_status="已批发现题各一次串行复核，私有采集单独审批")
    save(staged / "registry-additions.json", {"campaign": campaign, "contracts": [row for row, _ in pairs]})
    release = checked_dir(ROOT / "release/center-c022-registry", 12 * 1024**2, operation="Registry 数据包")
    inputs = {
        "install_c022_registry.py": (ROOT / "scripts/install_c022_registry.py").read_bytes(),
        "registry-additions.json": (staged / "registry-additions.json").read_bytes(),
        **{row["path"]: (staged / row["path"]).read_bytes() for row, _ in pairs},
    }
    target = pack_target(release / "ai2050-center-1.0.52-c022-registry.tar.gz",
                         sum(map(len, inputs.values())), len(inputs))
    with staging_file(target) as temporary:
        with tarfile.open(temporary, "w:gz") as archive:
            for name, content in inputs.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(content)
                entry.mode = 0o644
                archive.addfile(entry, io.BytesIO(content))
    target.with_suffix(target.suffix + ".sha256").write_text(f"{sha(target)}  {target.name}\n", encoding="ascii")
    print(f"C022 审批已绑定，Registry 数据包：{target.name}  SHA-256 {sha(target)}")


if __name__ == "__main__":
    main()
