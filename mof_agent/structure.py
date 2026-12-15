"""CIF input checks; these do not certify experimental synthesizability."""
import hashlib
import math
import warnings
from pathlib import Path


def copy_cif(source, destination):
    """Capture the exact input within the assessment's per-file limit."""
    size_limit = 25 * 1024 * 1024
    if not source.is_file() or source.suffix.lower() != ".cif":
        raise ValueError("Input must be an existing CIF file")
    if source.stat().st_size > size_limit:
        raise ValueError("CIF exceeds the configured interface's 25 MiB input limit")
    with source.open("rb") as stream:
        raw = stream.read(size_limit + 1)
    if len(raw) > size_limit:
        raise ValueError("CIF exceeds the configured interface's 25 MiB input limit")
    destination.parent.mkdir(exist_ok=True)
    destination.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def basic_eligible(structure):
    return (structure.get("status") == "success" and structure["ordered"]
            and not structure["has_atomic_overlap"] and structure["has_carbon"] and bool(structure["metals"]))


def inspect_cif(path, overlap_distance_A=0.5):
    from pymatgen.core import Structure
    import numpy as np
    path = Path(path)
    result = {"status": "failed", "cif_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    result["validation_scope"] = "CIF/basic composition checks; not certification of MOF topology or experimental synthesizability"
    try:
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            structure = Structure.from_file(path)
        if not len(structure) or not math.isfinite(structure.volume) or structure.volume <= 0:
            raise ValueError("Empty structure or non-positive cell volume")
        elements = sorted({element.symbol for element in structure.composition.elements})
        metals = sorted(element.symbol for element in structure.composition.elements if element.is_metal)
        result.update(status="success", formula=structure.composition.formula, sites=len(structure),
                      elements=elements, metals=metals, has_carbon="C" in elements,
                      ordered=bool(structure.is_ordered), volume_A3=float(structure.volume),
                      warnings=[str(w.message) for w in observed],
                      overlap_threshold_A=overlap_distance_A)
        if len(structure) <= 2500:
            distances = structure.distance_matrix
            np.fill_diagonal(distances, np.inf)
            minimum = float(np.min(distances))
            result["minimum_distinct_site_distance_A"] = minimum if math.isfinite(minimum) else None
            result["has_atomic_overlap"] = bool(minimum < overlap_distance_A)
            result["overlap_check"] = "completed"
        else:
            result.update(has_atomic_overlap=None, overlap_check="skipped above 2500 sites; bounded memory")
        if not np.isfinite(structure.frac_coords).all():
            raise ValueError("Non-finite atomic coordinates")
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    return result


def explicit_metal_symbols(labels):
    """Use literal element symbols. Complex node descriptions require separate identification."""
    from pymatgen.core import Element

    recognized = []
    for name in labels:
        try:
            if Element(name).is_metal:
                recognized.append(name)
        except (ValueError, TypeError):
            pass
    return recognized


def metadata_conflicts(metadata, structure):
    conflicts = []
    supplied = metadata.get("metal_nodes")
    if supplied and structure.get("status") == "success":
        recognized = explicit_metal_symbols(supplied)
        if recognized and set(recognized) != set(structure["metals"]):
            conflicts.append({"field": "metal_nodes", "metadata": recognized,
                              "structure": structure["metals"], "reason": "Explicit metal symbols disagree with CIF"})
    return conflicts
