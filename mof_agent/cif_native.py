"""Minimal high-precision CIF compatible with the pinned legacy native parser."""


def native_cif_text(structure):
    if not structure.is_ordered:
        raise ValueError("Native serialization requires ordered sites")
    # The legacy parser expects one complete loop row per line. CifWriter's
    # default line wrapping breaks high-precision rows even though that CIF is
    # valid. Write the limited P1 schema directly, keeping full float precision.
    lines = ["data_native_structure", "_symmetry_space_group_name_H-M 'P 1'", "_symmetry_Int_Tables_number 1"]
    for axis, value in zip("abc", structure.lattice.abc):
        lines.append(f"_cell_length_{axis} {value:.17g}")
    for angle, value in zip(["alpha", "beta", "gamma"], structure.lattice.angles):
        lines.append(f"_cell_angle_{angle} {value:.17g}")
    lines += ["loop_", "_symmetry_equiv_pos_as_xyz", "'x,y,z'", "loop_", "_atom_site_type_symbol", "_atom_site_label",
              "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_occupancy"]
    for index, site in enumerate(structure):
        symbol = site.specie.symbol
        coordinates = " ".join(f"{float(x):.17g}" for x in site.frac_coords)
        lines.append(f"{symbol} {symbol}{index} {coordinates} 1")
    return "\n".join(lines) + "\n"
