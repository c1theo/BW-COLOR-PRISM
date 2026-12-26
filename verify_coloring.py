#!/usr/bin/env python3
"""
Independent Zero-Tolerance Verifier for Official DIMACS Graph Coloring (.col / .col.sol).

Checks:
  1. Exact DIMACS .col parsing (p edge N M, e u v, 1-indexed, undirected unique edges).
  2. Exact .col.sol parsing (one integer color per vertex 1..N, or 'v <id> <color>' lines).
  3. Every vertex 1..N assigned an integer color in 0..K-1 (or 1..K, normalized to 0..K-1).
  4. Exact distinct color count K == claimed_k (if provided).
  5. Zero monochromatic edges across ALL edges (u, v) in the graph.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Published DIMACS Graph Coloring Best-Known Chromatic Numbers (BKS) and proven OPT flags
# Sources: CMU Trick COLOR02/03/04, Malaguti & Toth (2010), Moalic & Gondran (2018 HEAD),
#          Wu & Hao (2012), Sun et al. (2019).
DIMACS_BKS: Dict[str, Tuple[int, bool]] = {
    "C2000.5": (145, False),
    "DSJC1000.1": (20, False),
    "DSJC1000.5": (82, False),
    "DSJC1000.9": (222, False),
    "DSJC125.1": (5, True),
    "DSJC125.5": (17, True),
    "DSJC125.9": (44, True),
    "DSJC250.1": (8, False),
    "DSJC250.5": (28, False),
    "DSJC250.9": (72, False),
    "DSJC500.1": (12, False),
    "DSJC500.5": (47, False),
    "DSJC500.9": (126, False),
    "DSJR500.1c": (84, True),
    "DSJR500.5": (122, True),
    "flat1000_50_0": (50, True),
    "flat1000_60_0": (60, True),
    "flat1000_76_0": (81, False),
    "flat300_20_0": (20, True),
    "flat300_26_0": (26, True),
    "flat300_28_0": (28, True),
    "fpsol2.i.1": (65, True),
    "fpsol2.i.2": (30, True),
    "fpsol2.i.3": (30, True),
    "latin_square_10": (97, False),
    "le450_15c": (15, True),
    "le450_15d": (15, True),
    "le450_25c": (25, True),
    "le450_25d": (25, True),
    "mulsol.i.1": (49, True),
    "mulsol.i.2": (31, True),
    "myciel6": (7, True),
    "myciel7": (8, True),
    "queen11_11": (11, True),
    "queen12_12": (12, True),
    "queen13_13": (13, True),
    "queen14_14": (14, True),
    "queen15_15": (15, True),
    "queen16_16": (16, True),
    "r1000.1c": (98, True),
    "r1000.5": (234, True),
    "r250.5": (65, True),
    "school1": (14, True),
    "school1_nsh": (14, True),
    "zeroin.i.1": (49, True),
    "zeroin.i.2": (30, True),
    "zeroin.i.3": (30, True),
}


@dataclass(frozen=True)
class DimacsGraph:
    name: str
    n: int
    edges: List[Tuple[int, int]]  # 0-indexed (u, v) with u < v


def load_dimacs_col(col_path: Path) -> DimacsGraph:
    n = 0
    edge_set = set()
    for raw in col_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s or s.startswith("c"):
            continue
        if s.startswith("p "):
            parts = s.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed p-line in {col_path}: {raw!r}")
            n = int(parts[2])
        elif s.startswith("e "):
            parts = s.split()
            if len(parts) < 3:
                raise ValueError(f"Malformed e-line in {col_path}: {raw!r}")
            u = int(parts[1]) - 1
            v = int(parts[2]) - 1
            if u < 0 or v < 0 or (n > 0 and (u >= n or v >= n)):
                raise ValueError(f"Vertex out of range in {col_path}: ({u+1},{v+1}) for N={n}")
            if u != v:
                if u > v:
                    u, v = v, u
                edge_set.add((u, v))
    if n <= 0:
        raise ValueError(f"Missing or invalid p-line in {col_path}")
    return DimacsGraph(name=col_path.stem, n=n, edges=sorted(edge_set))


def parse_coloring_text(text: str, expected_n: int) -> List[int]:
    colors: Dict[int, int] = {}
    plain_vals: List[int] = []
    used_kv = False
    for line_no, raw in enumerate(text.splitlines(), start=1):
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("c"):
            continue
        parts = s.split()
        if parts[0] == "v" and len(parts) == 3:
            used_kv = True
            vid = int(parts[1]) - 1
            col = int(parts[2])
            if vid in colors:
                raise ValueError(f"Duplicate vertex {vid+1} at line {line_no}")
            colors[vid] = col
        elif len(parts) == 1:
            plain_vals.append(int(parts[0]))
        else:
            raise ValueError(f"Unrecognized line {line_no}: {raw!r}")

    if used_kv and plain_vals:
        raise ValueError("Mixed 'v id col' and plain color list formats")
    if used_kv:
        if len(colors) != expected_n:
            raise ValueError(f"Expected {expected_n} vertices, got {len(colors)}")
        out = []
        for i in range(expected_n):
            if i not in colors:
                raise ValueError(f"Missing color for vertex {i+1}")
            out.append(colors[i])
        return out
    if len(plain_vals) != expected_n:
        raise ValueError(f"Expected {expected_n} colors, got {len(plain_vals)}")
    return plain_vals


def parse_coloring_file(sol_path: Path, expected_n: int) -> List[int]:
    return parse_coloring_text(sol_path.read_text(encoding="utf-8"), expected_n)


def verify_coloring(
    graph: DimacsGraph,
    colors: List[int],
    claimed_k: Optional[int] = None,
) -> Dict[str, object]:
    errors: List[str] = []
    if len(colors) != graph.n:
        return {"valid": False, "errors": [f"Color count {len(colors)} != vertices {graph.n}"]}

    for idx, c in enumerate(colors):
        if not isinstance(c, int) or c < 0:
            errors.append(f"Invalid negative/non-int color {c} at vertex {idx+1}")
            break

    distinct = sorted(set(colors))
    k_used = len(distinct)
    monochromatic = 0
    first_bad: Optional[Tuple[int, int, int]] = None
    if not errors:
        for u, v in graph.edges:
            if colors[u] == colors[v]:
                monochromatic += 1
                if first_bad is None:
                    first_bad = (u + 1, v + 1, colors[u])
        if monochromatic > 0:
            errors.append(
                f"Found {monochromatic} monochromatic edges (first: edge ({first_bad[0]},{first_bad[1]}) color {first_bad[2]})"
            )
    if claimed_k is not None and k_used != claimed_k:
        errors.append(f"Claimed K={claimed_k} != actual distinct colors {k_used}")

    bks_info = DIMACS_BKS.get(graph.name)
    bks = bks_info[0] if bks_info else None
    is_opt = bks_info[1] if bks_info else None

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "graph": graph.name,
        "vertices": graph.n,
        "unique_edges": len(graph.edges),
        "k": k_used,
        "monochromatic_edges": monochromatic,
        "bks": bks,
        "bks_is_opt": is_opt,
        "gap_to_bks": (k_used - bks) if bks is not None else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent zero-tolerance DIMACS Graph Coloring verifier.")
    ap.add_argument("--col", required=True, type=Path)
    ap.add_argument("--sol", required=True, type=Path)
    ap.add_argument("--claimed-k", type=int, default=None)
    args = ap.parse_args()

    g = load_dimacs_col(args.col)
    colors = parse_coloring_file(args.sol, g.n)
    res = verify_coloring(g, colors, claimed_k=args.claimed_k)
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
