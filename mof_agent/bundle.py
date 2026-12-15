"""Package and verify the portable core of an assessment."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from tempfile import TemporaryDirectory
import zipfile

MANIFEST = "assessment_manifest.json"
TOOLS = {"synth", "thermal", "structure_checks"}
CANDIDATE_ID = re.compile(r"c[0-9]{4,}")
SHA256 = re.compile(r"[a-f0-9]{64}")


def file_sha256(path):
    with path.open("rb") as stream:
        return stream_sha256(stream)


def stream_sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def bundle_parts(name):
    path = PurePosixPath(name)
    if (not path.parts or str(path) != name or path.is_absolute()
            or ".." in path.parts or "\\" in name or "\x00" in name):
        raise ValueError("Invalid bundle path: " + name)
    return path.parts


def bundle_file(root, name):
    """Resolve a portable path without opening files outside the bundle."""
    cursor = root
    for part in bundle_parts(name):
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError("Symlink in core assessment bundle: " + name)
    if not cursor.is_file():
        raise ValueError("Missing core assessment file: " + name)
    return cursor


def thermal_retry_file(thermal, schema_version):
    kind = (thermal.get("input_preprocessing") or {}).get("kind")
    if kind == "rac_symmetry_expansion":
        return "expanded-cell/native-input.cif"
    if schema_version >= 2 and kind == "native_parse_retry":
        return "native-input.cif"
    return None


def thermal_diagnostics(thermal, cid, staged, schema_version):
    files = set()
    retried = thermal_retry_file(thermal, schema_version)
    prefix = f"tools/thermal/{cid}/"
    if retried:
        if not staged:
            raise ValueError("Thermal retry has no staged CIF: " + cid)
        preprocessing = thermal["input_preprocessing"]
        original_log = ("rac.log" if preprocessing["kind"] == "rac_symmetry_expansion"
                        else preprocessing["original_geometry_log"])
        files.update({prefix + retried, prefix + original_log})
    if schema_version >= 2:
        failure_log = thermal.get("geometry_failure", {}).get("log_path")
        if failure_log:
            files.add(prefix + failure_log)
        if thermal.get("rac_command", {}).get("returncode"):
            rac_log = "expanded-cell/rac.log" if retried == "expanded-cell/native-input.cif" else "rac.log"
            files.add(prefix + rac_log)
    return files


def required_files(assessment, exists, schema_version):
    files = {"assessment.json", "report.md", "knowledge_index.json"}
    source_directory = assessment["program_source_directory"]
    if source_directory != "program_source/mof_agent" or not assessment["program_sha256"]:
        raise ValueError("Missing or unsupported captured source layout")
    for name in assessment["program_sha256"]:
        if not name.endswith(".py") or PurePosixPath(name).name != name:
            raise ValueError("Invalid captured source name")
        files.add(source_directory + "/" + name)
    for trace in assessment["tool_trace"]:
        tool = trace["tool"]
        if tool not in TOOLS:
            raise ValueError("Unknown recorded worker " + str(tool))
        if exists(f"tools/{tool}.log"):
            files.add(f"tools/{tool}.log")
        if trace["status"] in {"success", "partial"} or exists(f"tools/{tool}/predictions.json"):
            files.add(f"tools/{tool}/predictions.json")
    staged = set(assessment["staged_candidate_ids"])
    if not all(isinstance(cid, str) and CANDIDATE_ID.fullmatch(cid) for cid in staged):
        raise ValueError("Invalid candidate identity in core bundle")
    files.update(f"inputs/{cid}.cif" for cid in staged)
    for candidate in assessment["candidates"]:
        cid, thermal = candidate["id"], candidate["thermal"]
        if not CANDIDATE_ID.fullmatch(cid):
            raise ValueError("Invalid candidate identity in core bundle")
        if schema_version >= 2:
            snapshot = candidate["input_snapshot"]
            status = snapshot["status"]
            expected = ({"staged": f"inputs/{cid}.cif", "rejected": f"rejected_inputs/{cid}.cif",
                         "unavailable": None}).get(status)
            if status not in {"staged", "rejected", "unavailable"} or snapshot.get("file") != expected or (
                    (cid in staged) != (status == "staged")):
                raise ValueError("Invalid input snapshot for " + cid)
            if expected:
                files.add(expected)
        files.update(thermal_diagnostics(thermal, cid, cid in staged, schema_version))
        if "thermal_variant" in candidate:
            if schema_version < 3:
                raise ValueError("Thermal variants require schema 3")
            variant = candidate["thermal_variant"]
            variant_id = cid + "-variant"
            snapshot = variant["input_snapshot"]
            status = snapshot["status"]
            variant_paths = {"staged": f"thermal_variant_inputs/{variant_id}.cif",
                             "rejected": f"rejected_thermal_variant_inputs/{variant_id}.cif", "unavailable": None}
            if status not in variant_paths or snapshot.get("file") != variant_paths[status] or (
                    status != "unavailable" and cid not in staged):
                raise ValueError("Invalid thermal variant input snapshot: " + cid)
            if variant_paths[status]:
                files.add(variant_paths[status])
            files.update(thermal_diagnostics(variant["prediction"], variant_id, status == "staged", schema_version))
    return files


def create_bundle_manifest(root, assessment):
    root = Path(root)
    version = 3 if any("thermal_variant" in candidate for candidate in assessment["candidates"]) else 2
    files = {name: file_sha256(bundle_file(root, name)) for name in
             sorted(required_files(assessment, lambda name: (root / name).is_file(), version))}
    path = root / MANIFEST
    temporary = root / (MANIFEST + ".tmp")
    temporary.write_text(json.dumps({"schema_version": version, "files": files}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return file_sha256(path)


def check_thermal_retry(thermal, cid, digest, hashes, schema_version):
    retried = thermal_retry_file(thermal, schema_version)
    if retried:
        preprocessing = thermal["input_preprocessing"]
        if (preprocessing["original_cif_sha256"] != digest or
                preprocessing["tool_cif_sha256"] != hashes[f"tools/thermal/{cid}/{retried}"]):
            raise ValueError("Thermal retry input differs from recorded CIF provenance: " + cid)


def check_recorded_provenance(assessment, hashes, index, schema_version):
    for name, digest in assessment["program_sha256"].items():
        if hashes["program_source/mof_agent/" + name] != digest:
            raise ValueError("Source snapshot differs from pre-execution record: " + name)
    candidates = {c["id"]: c for c in assessment["candidates"]}
    if len(candidates) != len(assessment["candidates"]):
        raise ValueError("Duplicate candidate identity")
    staged = set(assessment["staged_candidate_ids"])
    for cid in staged:
        candidate = candidates[cid]
        digest = hashes[f"inputs/{cid}.cif"]
        if digest != candidate["structure"].get("cif_sha256"):
            raise ValueError("Staged CIF differs from recorded candidate: " + cid)
        for tool in TOOLS:
            worker = candidate[tool]
            if worker.get("status") == "success" and worker.get("cif_sha256") != digest:
                raise ValueError(f"{cid} {tool} output refers to a different CIF")
        check_thermal_retry(candidate["thermal"], cid, digest, hashes, schema_version)
    revisions = {identifier: (revision, digest) for identifier, revision, digest in index}
    encoded = json.dumps(index, ensure_ascii=False, separators=(",", ":")).encode()
    if len(revisions) != len(index) or assessment["knowledge_snapshot"] != {
            "sha256": hashlib.sha256(encoded).hexdigest(), "active_records": len(index)}:
        raise ValueError("Knowledge index differs from the recorded batch snapshot")
    for candidate in candidates.values():
        if candidate["id"] not in staged and any(candidate[tool].get("status") == "success" for tool in TOOLS):
            raise ValueError("Successful prediction has no staged CIF")
        if schema_version >= 2 and candidate["input_snapshot"]["status"] == "rejected":
            if hashes[candidate["input_snapshot"]["file"]] != candidate["structure"].get("cif_sha256"):
                raise ValueError("Rejected input differs from recorded CIF provenance: " + candidate["id"])
        if (schema_version >= 2 and candidate["input_snapshot"]["status"] == "unavailable" and
                candidate["structure"].get("cif_sha256") is not None):
            raise ValueError("Known CIF hash has no input snapshot: " + candidate["id"])
        if "thermal_variant" in candidate:
            cid = candidate["id"]
            variant = candidate["thermal_variant"]
            snapshot = variant["input_snapshot"]
            prediction = variant["prediction"]
            digest = hashes[snapshot["file"]] if "file" in snapshot else None
            if (variant["original_cif_sha256"] != candidate["structure"].get("cif_sha256") or
                    digest != variant["structure"].get("cif_sha256")):
                raise ValueError("Thermal variant input differs from recorded CIF provenance: " + cid)
            if ((prediction["status"] == "success" or "cif_sha256" in prediction) and
                    (snapshot["status"] != "staged" or prediction.get("cif_sha256") != digest or
                     prediction.get("name") != cid + "-variant")):
                raise ValueError("Thermal variant output refers to a different CIF: " + cid)
            check_thermal_retry(prediction, cid + "-variant", digest, hashes, schema_version)
        conflict_examples = [issue["example_case"] for issue in candidate.get("metadata_conflicts", [])
                             if "example_case" in issue]
        for item in candidate["retrieved_cases"] + candidate["rules"] + conflict_examples:
            if revisions.get(item["id"]) != (item["revision"], item["sha256"]):
                raise ValueError("Cited record differs from the batch snapshot: " + item["id"])
        for case in candidate["retrieved_cases"]:
            text = json.dumps(case["record"], ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
            if hashlib.sha256(text).hexdigest() != case["sha256"]:
                raise ValueError("Case content differs from its recorded digest: " + case["id"])


def verify_files(open_file, exists, expected_manifest_sha256, config_path):
    with open_file(MANIFEST) as manifest_stream:
        raw = manifest_stream.read()
    manifest_digest = hashlib.sha256(raw).hexdigest()
    if expected_manifest_sha256 is not None and (not SHA256.fullmatch(expected_manifest_sha256)
                                                or expected_manifest_sha256 != manifest_digest):
        raise ValueError("Manifest SHA-256 differs from the expected digest")
    try:
        manifest = json.loads(raw)
        schema_version = manifest["schema_version"]
        if type(schema_version) is not int or schema_version not in {1, 2, 3}:
            raise ValueError("Unsupported bundle manifest schema")
        hashes = manifest["files"]
        if not isinstance(hashes, dict):
            raise ValueError("Bundle manifest files must be a mapping")
        with open_file("assessment.json") as stream:
            assessment = json.load(stream)
        if required_files(assessment, exists, schema_version) != set(hashes):
            raise ValueError("Manifest does not cover the recorded core files")
        for name, digest in hashes.items():
            with open_file(name) as stream:
                if stream_sha256(stream) != digest:
                    raise ValueError("Core assessment hash mismatch: " + name)
        with open_file("knowledge_index.json") as stream:
            check_recorded_provenance(assessment, hashes, json.load(stream), schema_version)
        if config_path is not None and file_sha256(Path(config_path)) != assessment["configuration_sha256"]:
            raise ValueError("Configuration file differs from the recorded input")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid bundle manifest or assessment structure") from exc
    return {"status": "success", "assessment_status": assessment["status"], "manifest_sha256": manifest_digest,
            "manifest_schema_version": schema_version,
            "checked_files": len(hashes), "configuration_checked": config_path is not None,
            "expected_digest_checked": expected_manifest_sha256 is not None}, set(hashes) | {MANIFEST}


def verify_bundle(directory, expected_manifest_sha256=None, config_path=None):
    root = Path(directory).resolve()
    receipt, _ = verify_files(lambda name: bundle_file(root, name).open("rb"),
                              lambda name: (root / name).is_file(), expected_manifest_sha256, config_path)
    return receipt


def verify_archive(path, expected_manifest_sha256=None, config_path=None):
    """Check an assessment ZIP directly, without extracting or executing archived code."""
    try:
        with zipfile.ZipFile(path) as archive:
            members = set()
            for entry in archive.infolist():
                name = entry.filename
                bundle_parts(entry.orig_filename)
                mode = entry.external_attr >> 16
                if name in members or entry.is_dir() or stat.S_ISLNK(mode) or entry.flag_bits & 1:
                    raise ValueError("Unsupported or duplicate archive member: " + name)
                members.add(name)

            def open_member(name):
                if name not in members:
                    raise ValueError("Missing core archive member: " + name)
                return archive.open(name)

            receipt, expected = verify_files(open_member, members.__contains__, expected_manifest_sha256, config_path)
            if members != expected:
                raise ValueError("Assessment archive contains unlisted files")
            return receipt
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ValueError("Invalid assessment ZIP: " + str(exc)) from exc


def pack_bundle(directory, path):
    root, path = Path(directory).resolve(), Path(path).absolute()
    receipt, names = verify_files(lambda name: bundle_file(root, name).open("rb"),
                                  lambda name: (root / name).is_file(), None, None)
    if path.exists() or path.is_symlink():
        raise FileExistsError("Archive already exists: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / "assessment.zip"
        with zipfile.ZipFile(temporary, "w") as archive:
            for name in sorted(names):
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                with bundle_file(root, name).open("rb") as source, archive.open(info, "w") as target:
                    shutil.copyfileobj(source, target)
        verify_archive(temporary, receipt["manifest_sha256"])
        os.link(temporary, path)
    return dict(receipt, archive=str(path), archive_sha256=file_sha256(path))
