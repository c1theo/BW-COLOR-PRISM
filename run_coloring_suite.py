#!/usr/bin/env python3
"""
Parallel Controlled Benchmark & Independent Verification Runner for BW-COLOR-PRISM
(Official DIMACS Graph Coloring Benchmarks).
Every single run is independently verified by verify_coloring.py (0 monochromatic edges,
exact distinct color count K, 0 drift). Solver receives ONLY the raw .col graph (zero BKS input).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

from verify_coloring import DIMACS_BKS, load_dimacs_col, parse_coloring_file, verify_coloring

ABLATION_MODES = ["dsatur", "rlf", "tabucol", "bw_color_prism"]
DEEP_MODES = ["tabucol", "bw_color_prism"]


def run_one_job(job: Dict[str, object]) -> Dict[str, object]:
    exe = str(job["exe"])
    col_path = Path(str(job["col_path"]))
    graph_name = str(job["graph"])
    mode = str(job["mode"])
    time_limit = float(job["time_limit"])
    threads = int(job["threads"])
    seed = int(job["seed"])
    keep_sol = job.get("keep_sol")

    if keep_sol:
        out_p = Path(str(keep_sol))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        fd, tmp_name = tempfile.mkstemp(prefix=f"col_{graph_name}_{mode}_", suffix=".col.sol")
        os.close(fd)
        out_p = Path(tmp_name)
        cleanup = True

    try:
        cmd = [
            exe,
            "--col", str(col_path),
            "--mode", mode,
            "--time", f"{time_limit:.3f}",
            "--threads", str(threads),
            "--seed", str(seed),
            "--out-sol", str(out_p),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(90, int(time_limit * 4 + 60)))
        if proc.returncode != 0:
            raise RuntimeError(f"Solver failed rc={proc.returncode} on {graph_name} {mode}: {proc.stderr.strip()}")
        raw = json.loads(proc.stdout.strip())
        g = load_dimacs_col(col_path)
        colors = parse_coloring_file(out_p, g.n)
        v = verify_coloring(g, colors, claimed_k=int(raw["k"]))
        if not v["valid"]:
            raise RuntimeError(f"INDEPENDENT VERIFICATION FAILED on {graph_name} {mode}: {v['errors']}")

        bks_info = DIMACS_BKS.get(graph_name)
        bks = bks_info[0] if bks_info else None
        is_opt = bks_info[1] if bks_info else None

        return {
            "graph": graph_name,
            "vertices": g.n,
            "unique_edges": len(g.edges),
            "mode": mode,
            "time_limit": time_limit,
            "threads": threads,
            "seed": seed,
            "init_k": int(raw["init_k"]),
            "k": int(raw["k"]),
            "bks": bks,
            "bks_is_opt": is_opt,
            "gap_to_bks": (int(raw["k"]) - bks) if bks is not None else None,
            "matched_bks": (int(raw["k"]) <= bks) if bks is not None else False,
            "verified": True,
            "monochromatic_edges": 0,
            "tabu_iters": int(raw["tabu_iters"]),
            "gpx_gens": int(raw["gpx_gens"]),
            "kempe_swaps": int(raw["kempe_swaps"]),
            "restarts": int(raw["restarts"]),
            "total_s": float(raw["total_s"]),
            "cert_file": str(out_p.name) if keep_sol else None,
        }
    finally:
        if cleanup and out_p.exists():
            out_p.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Parallel DIMACS Graph Coloring Benchmark Runner")
    ap.add_argument("--exe", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument("--certs-dir", type=Path, default=None)
    ap.add_argument("--suite", choices=["ablation", "deep"], required=True)
    ap.add_argument("--graphs", required=True, help="Comma-separated list of graph stems")
    ap.add_argument("--time", type=float, default=5.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--host-label", type=str, default="local")
    args = ap.parse_args()

    exe = args.exe.resolve()
    graphs = [g.strip() for g in args.graphs.split(",") if g.strip()]
    modes = ABLATION_MODES if args.suite == "ablation" else DEEP_MODES

    jobs: List[Dict[str, object]] = []
    for gname in graphs:
        cp = args.data_dir / f"{gname}.col"
        if not cp.exists():
            raise FileNotFoundError(f"Missing official .col file: {cp}")
        for mode in modes:
            keep = None
            if args.suite == "deep" and args.certs_dir and mode == "bw_color_prism":
                keep = str(args.certs_dir / f"{gname}_bw_color_prism.col.sol")
            jobs.append({
                "exe": str(exe),
                "col_path": str(cp),
                "graph": gname,
                "mode": mode,
                "time_limit": args.time,
                "threads": args.threads,
                "seed": args.seed,
                "keep_sol": keep,
            })

    t0 = time.time()
    print(
        f"[{args.host_label}] Starting suite={args.suite} jobs={len(jobs)} workers={args.workers} "
        f"time={args.time}s threads={args.threads} graphs={len(graphs)}",
        flush=True,
    )

    records: List[Dict[str, object]] = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one_job, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            rec = f.result()
            rec["host"] = args.host_label
            records.append(rec)
            done += 1
            if done % 8 == 0 or done == len(jobs):
                print(
                    f"[{args.host_label}] {done}/{len(jobs)} ({time.time() - t0:.1f}s) "
                    f"last={rec['graph']} {rec['mode']} K={rec['k']} (BKS={rec['bks']}, gap={rec['gap_to_bks']})",
                    flush=True,
                )

    records.sort(key=lambda r: (str(r["graph"]), str(r["mode"])))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": args.suite,
        "host": args.host_label,
        "graphs": graphs,
        "time_limit": args.time,
        "threads": args.threads,
        "seed": args.seed,
        "wall_s": round(time.time() - t0, 2),
        "total_runs": len(records),
        "verified_runs": sum(1 for r in records if r["verified"]),
        "records": records,
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[{args.host_label}] DONE suite={args.suite}: {payload['verified_runs']}/{payload['total_runs']} "
        f"verified in {payload['wall_s']}s -> {args.out_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
