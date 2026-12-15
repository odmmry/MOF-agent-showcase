"""Command-line assessment and local knowledge maintenance."""
import argparse
import json
from pathlib import Path


def knowledge_command(args):
    from .knowledge import KnowledgeStore
    store = KnowledgeStore(args.db)
    try:
        if args.operation == "import":
            records = [json.loads(line) for line in args.file.read_text().splitlines() if line.strip()]
            return {"imported": store.import_records(records, args.actor)}
        if args.operation == "put":
            return store.put(json.loads(args.file.read_text()), args.actor, args.expected_revision)
        if args.operation == "get":
            return store.get(args.id, include_archived=args.include_archived)
        if args.operation == "history":
            return store.history(args.id)
        if args.operation == "archive":
            return store.archive(args.id, args.actor, args.expected_revision)
        if args.operation == "export":
            with args.output.open("x") as handle:
                for item in store.records():
                    handle.write(json.dumps(item["record"], ensure_ascii=False, allow_nan=False) + "\n")
            return {"exported": str(args.output)}
        items = store.records(kind=args.kind, query=args.query)
        return {"total": len(items), "records": [{"id": x["id"], "revision": x["revision"],
                                                  "title": x["record"]["title"]} for x in items[:args.limit]]}
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description="MOF candidate assessment and evidence tools")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Create a new local config with explicit paths; never installs or contacts services")
    init.add_argument("--project-root", type=Path, required=True)
    init.add_argument("--output", type=Path, required=True)
    init.add_argument("--synth-python", default=".venv/bin/python")
    init.add_argument("--thermal-python", default=".venv-thermal/bin/python")
    init.add_argument("--synth-runtime", default="outputs/synth-runtime")
    init.add_argument("--thermal-runtime", default="outputs/thermal-runtime")
    init.add_argument("--thermal-enhancement")
    init.add_argument("--pu-reference", help="Explicit optional qualified P/U source model; omitted by default")
    init.add_argument("--distance-diagnostic", action="store_true",
                      help="Add research-only source scores using stable-v1 --pu-reference descriptors")
    init.add_argument("--structure-python")
    init.add_argument("--offline", action="store_true")
    init.add_argument("--response-format", choices=["json_schema", "json_object", "text"], default="json_schema")
    assess = sub.add_parser("assess")
    assess.add_argument("--input", nargs="+", action="extend", required=True, help="CIF files or directories; may be repeated")
    assess.add_argument("--config", type=Path, default=Path("configs/local.json"))
    assess.add_argument("--output", type=Path, required=True)
    assess.add_argument("--metadata", type=Path, help="Candidate metadata JSON, optionally with a cited thermal CIF variant")
    assess.add_argument("--target-temperature", type=float, help="Optional minimum desired temperature in Celsius")
    assess.add_argument("--no-llm", action="store_true", help="Explicit deterministic/offline report")
    verify = sub.add_parser("verify", help="Verify the saved assessment bundle without models or network")
    verify_source = verify.add_mutually_exclusive_group(required=True)
    verify_source.add_argument("--output", type=Path, help="Existing assessment directory")
    verify_source.add_argument("--archive", type=Path, help="Assessment ZIP to verify directly")
    verify.add_argument("--expected-manifest-sha256", help="SHA-256 received separately from the sender")
    verify.add_argument("--config", type=Path, help="Optional original configuration to compare")
    pack = sub.add_parser("pack", help="Export a verified assessment to a new ZIP")
    pack.add_argument("--assessment", type=Path, required=True, help="Completed assessment directory")
    pack.add_argument("--archive", type=Path, required=True, help="New ZIP file")
    doctor = sub.add_parser("doctor", help="Check local worker environments, assets and configuration without API requests")
    doctor.add_argument("--config", type=Path, default=Path("configs/local.json"))
    doctor.add_argument("--output", type=Path, help="Write a new JSON preflight report")
    doctor.add_argument("--no-llm", action="store_true", help="Check readiness for offline assess without requiring LLM credentials")
    kb = sub.add_parser("knowledge")
    kb.add_argument("--db", type=Path, required=True)
    ops = kb.add_subparsers(dest="operation", required=True)
    for name in ["import", "put"]:
        item = ops.add_parser(name)
        item.add_argument("--file", type=Path, required=True)
        item.add_argument("--actor", required=True)
        if name == "put":
            item.add_argument("--expected-revision", type=int)
    for name in ["get", "history", "archive"]:
        item = ops.add_parser(name)
        item.add_argument("--id", required=True)
        if name == "get":
            item.add_argument("--include-archived", action="store_true")
        if name == "archive":
            item.add_argument("--actor", required=True)
            item.add_argument("--expected-revision", type=int, required=True)
    item = ops.add_parser("search")
    item.add_argument("--query")
    item.add_argument("--kind", choices=["case", "rule"])
    item.add_argument("--limit", type=int, default=20)
    item = ops.add_parser("export")
    item.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "init":
            from .configuration import create_config
            result = create_config(args.project_root, args.output, args.synth_python, args.thermal_python,
                                   args.synth_runtime, args.thermal_runtime, args.thermal_enhancement,
                                   args.structure_python, args.offline, args.response_format, pu_reference=args.pu_reference,
                                   distance_diagnostic=args.distance_diagnostic)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "doctor":
            from .diagnostics import diagnose
            result = diagnose(args.config, no_llm=args.no_llm)
            rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
            if args.output:
                with args.output.open("x") as handle:
                    handle.write(rendered + "\n")
            print(rendered)
            if result["status"] != "success":
                raise SystemExit(2)
        elif args.command == "knowledge":
            print(json.dumps(knowledge_command(args), ensure_ascii=False, indent=2, allow_nan=False))
        elif args.command == "verify":
            from .bundle import verify_archive, verify_bundle
            verifier = verify_archive if args.archive else verify_bundle
            print(json.dumps(verifier(args.archive or args.output, args.expected_manifest_sha256, args.config), indent=2))
        elif args.command == "pack":
            from .bundle import pack_bundle
            print(json.dumps(pack_bundle(args.assessment, args.archive), ensure_ascii=False, indent=2))
        else:
            from .assessment import assess_candidates
            from .bundle import MANIFEST, file_sha256
            result = assess_candidates(args.input, args.config, args.output, args.metadata, args.no_llm, args.target_temperature)
            print(json.dumps({"status": result["status"], "candidates": len(result["candidates"]),
                              "failed_candidates": result["failed_candidates"], "failed_tools": result.get("failed_tools", []),
                              "output": str(args.output),
                              "manifest_sha256": file_sha256(args.output / MANIFEST)}, ensure_ascii=False, indent=2))
            if result["status"] != "success":
                raise SystemExit(2)
    except (ValueError, OSError) as exc:
        parser.exit(2, "mof-agent: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
