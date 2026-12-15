"""Local evidence store with provenance, revisions and recoverable archival."""
import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


def validate_record(record):
    if not isinstance(record, dict) or record.get("kind") not in {"case", "rule"}:
        raise ValueError("Evidence kind must be case or rule")
    for key in ["id", "title", "text"]:
        if not isinstance(record.get(key), str) or not record[key].strip() or len(record[key]) > 20000:
            raise ValueError("Evidence requires nonempty " + key)
    source = record.get("source")
    if not isinstance(source, dict) or any(not isinstance(source.get(k), str) or not source[k].strip() for k in ["reference", "type"]):
        raise ValueError("Evidence must state source.type and source.reference")
    for field in ("url", "phase_table_url"):
        address = source.get(field)
        if not address:
            continue
        if not isinstance(address, str):
            raise ValueError("Source URL must be text")
        url = urlsplit(address)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
            raise ValueError("Source URL must be an ordinary HTTP(S) reference")
    if "active" in record and not isinstance(record["active"], bool):
        raise ValueError("active must be a boolean")
    review = record.get("expert_review", {"status": "draft"})
    if not isinstance(review, dict) or review.get("status") not in {"draft", "approved"}:
        raise ValueError("Expert review status must be draft or approved")
    if review["status"] == "approved" and any(
            not isinstance(review.get(field), str) or not review[field].strip()
            for field in ("reviewer", "reviewed_at")):
        raise ValueError("Approved expert records require reviewer and reviewed_at")
    if record["kind"] == "rule":
        if record.get("judgment") not in {"supported", "risk"} or record.get("topic") not in {"synthesis", "thermal", "structure"}:
            raise ValueError("Rule requires a topic and supported/risk judgment")
        conditions = record.get("conditions")
        if not isinstance(conditions, list) or not 1 <= len(conditions) <= 20:
            raise ValueError("Rule requires explicit conditions")
        for item in conditions:
            if not isinstance(item, dict) or not isinstance(item.get("field"), str):
                raise ValueError("Invalid rule condition")
            if item.get("op") not in {"eq", "ne", "lt", "lte", "gt", "gte", "contains", "exists"}:
                raise ValueError("Unsupported rule operator")
            if not item["field"].startswith(("metadata.", "structure.", "synth.", "thermal.")):
                raise ValueError("Rule field must be a candidate fact path")
    if record["kind"] == "case":
        if "retrieval_scope" in record:
            if record["retrieval_scope"] != "same_material" or not isinstance(record.get("material_id"), str) or not record["material_id"].strip():
                raise ValueError("Condition-scoped cases require same_material and material_id")
        if record.get("topic") not in {"thermal", "synthesis"}:
            raise ValueError("Case topic must be thermal or synthesis")
        for field in ["metal_nodes", "linkers"]:
            if field in record and (not isinstance(record[field], list) or any(not isinstance(x, str) for x in record[field])):
                raise ValueError(field + " must contain string labels")
        if record.get("cif_sha256") and not re.fullmatch(r"[a-fA-F0-9]{64}", record["cif_sha256"]):
            raise ValueError("Invalid case CIF hash")
        if "thermal_stability_C" in record and (isinstance(record["thermal_stability_C"], bool) or
                not isinstance(record["thermal_stability_C"], (int, float)) or not math.isfinite(record["thermal_stability_C"])):
            raise ValueError("Case temperature must be finite numeric data")
        if "synthesis_outcome" in record and record["synthesis_outcome"] not in {"success", "failure", "unknown"}:
            raise ValueError("Unsupported synthesis outcome")
    # Reject NaN/Infinity in persisted facts before SQLite/JSON consumers diverge.
    json.dumps(record, ensure_ascii=False, allow_nan=False)
    return record


def review_is_stale(previous, record):
    old = previous.get("expert_review", {})
    new = record.get("expert_review", {})
    if old.get("status") != "approved" or new.get("status") != "approved":
        return False
    if (old.get("reviewer"), old.get("reviewed_at")) != (new.get("reviewer"), new.get("reviewed_at")):
        return False
    ignored = {"active", "expert_review"}
    old_content = {k: v for k, v in previous.items() if k not in ignored}
    new_content = {k: v for k, v in record.items() if k not in ignored}
    return json.dumps(old_content, sort_keys=True) != json.dumps(new_content, sort_keys=True)


class KnowledgeSnapshot:
    """Active evidence captured by a single database read for one assessment."""

    def __init__(self, records):
        self._by_id = {item["id"]: item for item in records}
        self._by_kind = {kind: [r for r in records if r["record"]["kind"] == kind]
                         for kind in ("rule", "case")}
        self.index = [[r["id"], r["revision"], r["sha256"]] for r in records]
        encoded = json.dumps(self.index, ensure_ascii=False, separators=(",", ":")).encode()
        self.provenance = {"sha256": hashlib.sha256(encoded).hexdigest(),
                           "active_records": len(records)}

    def get(self, identifier):
        return self._by_id.get(identifier)

    def records(self, kind):
        return self._by_kind.get(kind, [])


class KnowledgeStore:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=15)
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, record TEXT NOT NULL,
                revision INTEGER NOT NULL, active INTEGER NOT NULL, digest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS history (id TEXT NOT NULL, revision INTEGER NOT NULL,
                record TEXT NOT NULL, active INTEGER NOT NULL, digest TEXT NOT NULL,
                actor TEXT NOT NULL, changed_at TEXT NOT NULL, PRIMARY KEY(id, revision));
        """)

    def close(self):
        self.connection.close()

    def has_records(self):
        return self.connection.execute("SELECT 1 FROM records LIMIT 1").fetchone() is not None

    def import_records(self, records, actor, only_if_empty=False):
        if not actor:
            raise ValueError("Import actor is required")
        records = [validate_record(r) for r in records]
        if len({r["id"] for r in records}) != len(records):
            raise ValueError("Duplicate IDs in import")
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            if only_if_empty and self.has_records():
                return 0
            for r in records:
                if self.connection.execute("SELECT 1 FROM records WHERE id=?", (r["id"],)).fetchone():
                    raise ValueError("Import cannot overwrite existing evidence: " + r["id"])
            for r in records:
                text = json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False)
                digest = hashlib.sha256(text.encode()).hexdigest()
                active = int(r.get("active", True))
                self.connection.execute("INSERT INTO records VALUES (?,?,?,?,?)", (r["id"], text, 1, active, digest))
                self.connection.execute("INSERT INTO history VALUES (?,?,?,?,?,?,?)",
                                        (r["id"], 1, text, active, digest, actor, datetime.now(timezone.utc).isoformat()))
        return len(records)

    def put(self, record, actor, expected_revision=None):
        validate_record(record)
        if not actor:
            raise ValueError("An actor is required for the audit trail")
        review_reset = False
        with self.connection:
            # Acquire the write lock before checking the revision.
            self.connection.execute("BEGIN IMMEDIATE")
            old = self.connection.execute("SELECT revision,record FROM records WHERE id=?", (record["id"],)).fetchone()
            if old and expected_revision != old[0]:
                raise ValueError("Revision conflict; read current record before updating")
            if not old and expected_revision not in (None, 0):
                raise ValueError("Cannot update a missing record")
            if old and review_is_stale(json.loads(old[1]), record):
                record = dict(record, expert_review={"status": "draft", "reason":
                    "Evidence content changed after approval. Review this revision before approval."})
                review_reset = True
            revision = old[0] + 1 if old else 1
            active = int(record.get("active", True))
            text = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
            digest = hashlib.sha256(text.encode()).hexdigest()
            self.connection.execute("INSERT OR REPLACE INTO records VALUES (?,?,?,?,?)",
                                    (record["id"], text, revision, active, digest))
            self.connection.execute("INSERT INTO history VALUES (?,?,?,?,?,?,?)",
                                    (record["id"], revision, text, active, digest, actor,
                                     datetime.now(timezone.utc).isoformat()))
        result = {"id": record["id"], "revision": revision, "sha256": digest, "record": record}
        if review_reset:
            result["review_reset"] = True
        return result

    def get(self, identifier, include_archived=False):
        row = self.connection.execute("SELECT record,revision,active,digest FROM records WHERE id=?", (identifier,)).fetchone()
        if not row or (not row[2] and not include_archived):
            return None
        return {"id": identifier, "revision": row[1], "sha256": row[3], "record": json.loads(row[0])}

    def records(self, kind=None, query=None):
        output = []
        for identifier, text, revision, digest in self.connection.execute(
                "SELECT id,record,revision,digest FROM records WHERE active=1 ORDER BY id"):
            record = json.loads(text)
            if kind and record["kind"] != kind:
                continue
            if query and query.casefold() not in json.dumps(record, ensure_ascii=False).casefold():
                continue
            output.append({"id": identifier, "revision": revision, "sha256": digest, "record": record})
        return output

    def snapshot(self):
        return KnowledgeSnapshot(self.records())

    def archive(self, identifier, actor, expected_revision):
        item = self.get(identifier, include_archived=True)
        if not item:
            raise ValueError("Missing evidence record")
        record = dict(item["record"], active=False)
        return self.put(record, actor, expected_revision)

    def history(self, identifier):
        return [{"revision": r[0], "record": json.loads(r[1]), "active": bool(r[2]),
                 "sha256": r[3], "actor": r[4], "changed_at": r[5]}
                for r in self.connection.execute("SELECT revision,record,active,digest,actor,changed_at FROM history WHERE id=? ORDER BY revision", (identifier,))]


def lookup(candidate, path):
    value = candidate
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def unavailable_rule_field(candidate, path):
    if path.startswith("metadata.") and any(
            issue["field"] == path.split(".")[1] for issue in candidate.get("metadata_conflicts", [])):
        return "Conflicting metadata requires verification"
    reference = lookup(candidate, "synth.mof_pu_reference")
    if (path.startswith("synth.mof_pu_reference.") and isinstance(reference, dict) and
            reference.get("ranking_eligible") is False):
        return "Reference uses a distinct graph-policy profile and is research-only in this pipeline"
    return None


def condition_matches(candidate, condition):
    if unavailable_rule_field(candidate, condition["field"]):
        return None
    value = lookup(candidate, condition["field"])
    operator = condition["op"]
    if operator == "exists":
        return (value is not None) == condition.get("value", True)
    if value is None:
        return None
    target = condition.get("value")
    if operator in {"lt", "lte", "gt", "gte"}:
        if isinstance(value, bool) or isinstance(target, bool) or not isinstance(value, (int, float)) or not isinstance(target, (int, float)):
            return None
        if not math.isfinite(value) or not math.isfinite(target):
            return None
        return {"lt": value < target, "lte": value <= target, "gt": value > target, "gte": value >= target}[operator]
    if operator == "contains":
        try:
            return target in value if isinstance(value, (str, list, dict)) else None
        except TypeError:
            return None
    if operator == "eq":
        return value == target
    return value != target


def evaluate_rules(store, candidate):
    results = []
    for item in store.records(kind="rule"):
        rule = item["record"]
        matches = [condition_matches(candidate, c) for c in rule["conditions"]]
        if False in matches:
            continue
        reviewed = rule.get("expert_review", {}).get("status") == "approved"
        status = "unknown" if None in matches else (rule["judgment"] if reviewed else "draft")
        results.append({"id": item["id"], "revision": item["revision"], "sha256": item["sha256"],
                        "topic": rule["topic"], "judgment": status, "explanation": rule["text"],
                        "source": rule["source"], "expert_review": rule.get("expert_review", {"status": "draft"}),
                        "conditions": rule["conditions"]})
        unavailable = {}
        for condition in rule["conditions"]:
            path = condition["field"]
            reason = unavailable_rule_field(candidate, path)
            if reason:
                unavailable[path] = reason
        if unavailable:
            results[-1]["unavailable_fields"] = list(unavailable)
            results[-1]["unavailable_reason"] = "; ".join(dict.fromkeys(unavailable.values()))
    return results
