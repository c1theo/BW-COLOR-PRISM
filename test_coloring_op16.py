#!/usr/bin/env python3
"""
Hostile OP-16 Independent Verification Suite for BW-COLOR-PRISM
(Official DIMACS Graph Coloring Benchmark Suite, 45 Graphs).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import pytest
from scipy.stats import wilcoxon

from verify_coloring import (
    DIMACS_BKS,
    load_dimacs_col,
    parse_coloring_file,
    parse_coloring_text,
    verify_coloring,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"
EXE = ROOT / ("bw_color_prism.exe" if (ROOT / "bw_color_prism.exe").exists() else "bw_color_prism")


def test_01_official_45_col_sha256_manifest() -> None:
    mpath = DATA_DIR / "manifest_sha256.json"
    assert mpath.exists(), "Missing data/manifest_sha256.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert len(manifest) == 45, f"Expected 45 official DIMACS graphs, found {len(manifest)}"
    for gname, meta in manifest.items():
        cp = DATA_DIR / meta["file"]
        assert cp.exists(), f"Missing .col file {cp}"
        b = cp.read_bytes()
        assert len(b) == meta["bytes"]
        assert hashlib.sha256(b).hexdigest() == meta["sha256"]
        assert gname in DIMACS_BKS, f"Missing published BKS entry for {gname}"


def test_02_hostile_negative_controls() -> None:
    g = load_dimacs_col(DATA_DIR / "myciel6.col")
    # Build a valid coloring (trivial unique color per vertex)
    valid_col = list(range(g.n))
    res = verify_coloring(g, valid_col, claimed_k=g.n)
    assert res["valid"] and res["monochromatic_edges"] == 0

    # NC1: Single monochromatic edge
    u0, v0 = g.edges[0]
    nc1 = list(valid_col)
    nc1[v0] = nc1[u0]
    r1 = verify_coloring(g, nc1)
    assert not r1["valid"] and r1["monochromatic_edges"] >= 1

    # NC2: Missing vertex (too short)
    assert not verify_coloring(g, valid_col[:-1])["valid"]

    # NC3: Extra vertex (too long)
    assert not verify_coloring(g, valid_col + [0])["valid"]

    # NC4: Negative color
    nc4 = list(valid_col)
    nc4[0] = -1
    assert not verify_coloring(g, nc4)["valid"]

    # NC5: Claimed K off-by-1 drift
    assert not verify_coloring(g, valid_col, claimed_k=g.n - 1)["valid"]

    # NC6: Duplicate vertex in 'v id col' format
    with pytest.raises(ValueError):
        parse_coloring_text("v 1 0\nv 1 1\n", 2)

    # NC7: Corrupt non-integer color line
    with pytest.raises(ValueError):
        parse_coloring_text("0\nabc\n", 2)

    # NC8: Empty coloring text
    with pytest.raises(ValueError):
        parse_coloring_text("", g.n)


def test_03_live_cpp_all_4_modes_roundtrip(tmp_path: Path) -> None:
    assert EXE.exists(), f"Missing compiled binary {EXE}"
    cp = DATA_DIR / "DSJC125.5.col"
    g = load_dimacs_col(cp)
    ks: Dict[str, int] = {}
    for mode in ["dsatur", "rlf", "tabucol", "bw_color_prism"]:
        sp = tmp_path / f"rt_{mode}.col.sol"
        proc = subprocess.run(
            [str(EXE), "--col", str(cp), "--mode", mode, "--time", "1.0", "--threads", "1", "--seed", "42", "--out-sol", str(sp)],
            capture_output=True, text=True, check=True,
        )
        d = json.loads(proc.stdout.strip())
        v = verify_coloring(g, parse_coloring_file(sp, g.n), claimed_k=int(d["k"]))
        assert v["valid"], f"Live roundtrip verification failed for {mode}: {v['errors']}"
        ks[mode] = int(d["k"])
    assert ks["bw_color_prism"] <= ks["dsatur"]
    assert ks["bw_color_prism"] <= ks["rlf"]


def test_04_all_45_saved_disk_certificates_zero_drift() -> None:
    summary = json.loads((RESULTS_DIR / "dimacs_coloring_summary.json").read_text(encoding="utf-8"))
    deep_records = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))["records"]
    bw_deep = {r["graph"]: r for r in deep_records if r["mode"] == "bw_color_prism"}
    assert len(bw_deep) == 45

    cert_files = sorted(CERTS_DIR.glob("*.col.sol"))
    assert len(cert_files) == 45, f"Expected 45 saved .col.sol certs, found {len(cert_files)}"

    verified = 0
    for gname, rec in sorted(bw_deep.items()):
        cf = CERTS_DIR / rec["cert_file"]
        assert cf.exists(), f"Missing cert file {cf}"
        g = load_dimacs_col(DATA_DIR / f"{gname}.col")
        colors = parse_coloring_file(cf, g.n)
        v = verify_coloring(g, colors, claimed_k=int(rec["k"]))
        assert v["valid"], f"Cert {cf.name} failed verification: {v['errors']}"
        assert v["monochromatic_edges"] == 0
        verified += 1

    assert verified == 45
    assert summary["certs_verified_on_disk"] == 45


def test_05_summary_statistics_exact_replay() -> None:
    summary = json.loads((RESULTS_DIR / "dimacs_coloring_summary.json").read_text(encoding="utf-8"))
    abl = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))["records"]
    deep = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))["records"]
    assert len(abl) == 180, f"Expected 180 ablation runs (45x4), got {len(abl)}"
    assert len(deep) == 90, f"Expected 90 deep runs (45x2), got {len(deep)}"

    by_abl: Dict[Tuple[str, str], dict] = {(r["graph"], r["mode"]): r for r in abl}
    graphs = sorted({r["graph"] for r in abl})
    assert len(graphs) == 45

    # Exact replay of Sum-K and Wilcoxon bw_color_prism vs tabucol
    sum_k_bw = sum(int(by_abl[(g, "bw_color_prism")]["k"]) for g in graphs)
    sum_k_tc = sum(int(by_abl[(g, "tabucol")]["k"]) for g in graphs)
    assert summary["ablation_arms"]["bw_color_prism"]["sum_k"] == sum_k_bw
    assert summary["ablation_arms"]["tabucol"]["sum_k"] == sum_k_tc

    diffs = [int(by_abl[(g, "tabucol")]["k"]) - int(by_abl[(g, "bw_color_prism")]["k"]) for g in graphs]
    wins = sum(1 for d in diffs if d > 0)
    ties = sum(1 for d in diffs if d == 0)
    losses = sum(1 for d in diffs if d < 0)
    assert summary["ablation_paired"]["bw_vs_tabucol"]["wins"] == wins
    assert summary["ablation_paired"]["bw_vs_tabucol"]["ties"] == ties
    assert summary["ablation_paired"]["bw_vs_tabucol"]["losses"] == losses
    nz = [d for d in diffs if d != 0]
    if nz:
        p = float(wilcoxon(nz, alternative="two-sided").pvalue)
        assert abs(p - float(summary["ablation_paired"]["bw_vs_tabucol"]["wilcoxon_p"])) < 1e-12


def test_06_zero_em_dash_and_zero_leak_hygiene() -> None:
    forbidden = [
        "op" + "al",
        "per" + "sa",
        "tally" + "up",
        "reserved" + "up",
        "bespok" + "ey",
        "fb " + "holdings",
        "si-" + "foundry",
        "red" + "team",
    ]
    checked = 0
    for ext in ("*.cpp", "*.py", "*.md", "*.json"):
        for p in ROOT.rglob(ext):
            if p.name == Path(__file__).name or "data" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"Em dash found in {p}"
            low = txt.lower()
            for term in forbidden:
                if term == "op" + "al":
                    assert not re.search(r"\b" + re.escape(term) + r"\b", low), f"Leak {term!r} in {p}"
                else:
                    assert term not in low, f"Leak {term!r} in {p}"
            checked += 1
    assert checked >= 6

    report = ROOT / "BW_COLOR_PRISM_REPORT.md"
    dash = RESULTS_DIR / "bw_color_prism_dashboard.png"
    assert report.exists() and report.stat().st_size > 4000
    assert dash.exists() and dash.stat().st_size > 100000
