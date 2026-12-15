"""Compare two periodic bond graphs as evidence for crystal identity review."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import warnings

from mof_agent.assessment import discover_inputs
from mof_agent.structure import inspect_cif


def summarize_graph(graph):
    from pymatgen.analysis.dimensionality import get_structure_components

    dimensions, metal_carbon = Counter(), Counter()
    for component in get_structure_components(graph, inc_site_ids=True):
        dimension = int(component["dimensionality"])
        elements = {graph.structure[index].specie for index in component["site_ids"]}
        dimensions[dimension] += 1
        if any(e.is_metal for e in elements) and any(e.symbol == "C" for e in elements):
            metal_carbon[dimension] += 1
    return {
        "components_by_dimension": dict(sorted(dimensions.items())),
        "metal_and_carbon_components_by_dimension": dict(sorted(metal_carbon.items())),
        "maximum_metal_and_carbon_component_dimension": max(metal_carbon, default=None),
    }


def compare_methods(methods):
    if any(result["status"] != "success" for result in methods.values()):
        return "method_incomplete"
    dimensions = {result["maximum_metal_and_carbon_component_dimension"] for result in methods.values()}
    if len(dimensions) != 1:
        return "dimensionality_disagreement"
    dimension, = dimensions
    if dimension is None:
        return "no_metal_and_carbon_component_detected"
    return "agreement_on_periodic_extension" if dimension > 0 else "agreement_on_finite_components"


def audit_cif(path):
    from pymatgen.analysis.local_env import CrystalNN, JmolNN
    from pymatgen.core import Structure

    row = {"input": path.name}
    try:
        if path.stat().st_size > 25 * 1024 * 1024:
            return dict(row, status="skipped", reason="input_exceeds_25_MiB")
        basic = inspect_cif(path)
    except OSError:
        return dict(row, status="failed", reason="input_unreadable")
    row.update(cif_sha256=basic["cif_sha256"], sites=basic.get("sites"), formula=basic.get("formula"))
    if basic["status"] != "success":
        return dict(row, status="failed", reason="cif_parse_failed", detail=basic.get("error"))
    if not basic["ordered"]:
        return dict(row, status="skipped", reason="disordered_sites")
    if basic["has_atomic_overlap"] is not False or not basic["metals"] or not basic["has_carbon"]:
        return dict(row, status="skipped", reason="basic_structure_checks_incomplete_or_failed")
    with warnings.catch_warnings():
        # The basic parse already recorded parser warnings for these bytes.
        warnings.simplefilter("ignore")
        structure = Structure.from_file(path)
    methods = {}
    for method in (CrystalNN(), JmolNN()):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                result = dict(status="success", **summarize_graph(method.get_bonded_structure(structure)))
            except Exception as exc:
                result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        result["warnings"] = list(dict.fromkeys(str(item.message) for item in captured))
        methods[type(method).__name__] = result
    agreement = compare_methods(methods)
    status = "partial" if agreement == "method_incomplete" else "success"
    return dict(row, status=status, comparison=agreement, methods=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    report = {"scope": __doc__, "pymatgen_version": version("pymatgen"), "methods": ["CrystalNN", "JmolNN"],
              "automated_positive_label": False, "candidates": [audit_cif(path) for path in discover_inputs(args.input)]}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
