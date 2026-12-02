"""Write triangulated CAD geometry to ASCII STL."""
from pathlib import Path


def write_ascii_stl(stl_path: Path, name: str, vertices: list[tuple[float, float, float]]) -> None:
    def normal(a, b, c):
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        length = (nx * nx + ny * ny + nz * nz) ** 0.5
        if length == 0:
            return 0.0, 0.0, 0.0
        return nx / length, ny / length, nz / length

    name = name.encode("ascii", errors="replace").decode("ascii")
    with stl_path.open("w", encoding="ascii", newline="\n") as f:
        f.write(f"solid {name}\n")
        for i in range(0, len(vertices), 3):
            tri = vertices[i : i + 3]
            nx, ny, nz = normal(tri[0], tri[1], tri[2])
            f.write(f"  facet normal {nx:.9g} {ny:.9g} {nz:.9g}\n")
            f.write("    outer loop\n")
            for x, y, z in tri:
                f.write(f"      vertex {x:.17g} {y:.17g} {z:.17g}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {name}\n")
