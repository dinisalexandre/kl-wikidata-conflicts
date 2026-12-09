"""Evaluate extraction quality of basic vs. evidence prompts.

Computes per-prompt and per-(prompt, property) metrics:
  1. % extracted triples correct (with 95% bootstrap CI)
  2. % supported by the text provided as evidence (evidence rows only, with 95% bootstrap CI)
  3. Count already in Wikidata (label == "same")
  4. Count of new triples produced (label in {"new", "outdated"})
  5. Count of those new triples that are correct (value_correct == "yes")
  6. Duplicates per prompt (university_qid, property, normalised value)
  7. Paired exact McNemar test on unique triples (indicative, small n)

Exits cleanly with "no labels yet" if label and value_correct columns are empty.

Usage:
  python src/eval/extraction_metrics.py --queue data/annotations/queue.csv --second-pass data/annotations/second_pass_sheet.csv
  python src/eval/extraction_metrics.py --queue data/annotations/mock_queue.csv --second-pass data/annotations/mock_second_pass.csv --mock --out-csv results/mock_extraction_metrics.csv --fig-dir results/mock_figures --tex-out results/mock_extraction_metrics_table.tex
"""
import argparse
import csv
import math
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def norm_val(prop: str, val: str) -> str:
    """Normalize value for duplicate detection (matches summarize_extractions.py)."""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode().lower()
    if prop == "students":
        digits = re.sub(r"[^\d]", "", s)
        return digits or s.strip()
    if prop == "qs_ranking":
        return re.sub(r"\s+", "", s).lstrip("#")
    return " ".join(s.replace(".", " ").split())


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_second_pass_template(queue_path: Path, out_path: Path) -> int:
    """Write an empty second-pass sheet with one row per unique triple."""
    rows = read_csv(queue_path)
    seen: dict[tuple[str, str, str], dict] = {}
    for r in rows:
        key = (r["university_qid"], r["property"], r["value"])
        if key not in seen:
            seen[key] = {
                "university_qid": key[0],
                "property": key[1],
                "value": key[2],
                "page_url": r.get("page_url", ""),
                "sentence": r.get("sentence", ""),
                "prompts": r.get("prompt", ""),
                "value_correct": "",
                "evidence_valid": "",
                "notes": "",
            }
        else:
            existing_p = set(seen[key]["prompts"].split("+"))
            existing_p.add(r.get("prompt", ""))
            seen[key]["prompts"] = "+".join(sorted(p for p in existing_p if p))
            if not seen[key]["sentence"] and r.get("sentence"):
                seen[key]["sentence"] = r.get("sentence", "")

    cols = [
        "uid",
        "university_qid",
        "property",
        "value",
        "page_url",
        "sentence",
        "prompts",
        "value_correct",
        "evidence_valid",
        "notes",
    ]
    out_rows = []
    for i, key in enumerate(sorted(seen), 1):
        row = {"uid": f"U{i:03d}", **seen[key]}
        out_rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    return len(out_rows)


def bootstrap_ci(binary_vals: list[int], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via percentile bootstrap."""
    n = len(binary_vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(binary_vals) / n
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [binary_vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return mean, lo, hi


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Two-sided exact binomial test for McNemar discordant pairs."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    p_one_tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2.0 * p_one_tail)


def merge_annotations(queue_rows: list[dict], second_pass_rows: list[dict] | None) -> list[dict]:
    """Merge second-pass (value_correct, evidence_valid) into queue rows by (qid, prop, value)."""
    sp_map: dict[tuple[str, str, str], dict] = {}
    if second_pass_rows:
        for r in second_pass_rows:
            key = (r["university_qid"].strip(), r["property"].strip(), r["value"].strip())
            sp_map[key] = r

    merged = []
    for r in queue_rows:
        row = dict(r)
        key = (row["university_qid"].strip(), row["property"].strip(), row["value"].strip())
        sp = sp_map.get(key, {})
        if not (row.get("value_correct") or "").strip() and sp.get("value_correct"):
            row["value_correct"] = sp["value_correct"].strip().lower()
        else:
            row["value_correct"] = (row.get("value_correct") or "").strip().lower()

        if sp.get("evidence_valid"):
            row["evidence_valid_eval"] = sp["evidence_valid"].strip().lower()
        else:
            row["evidence_valid_eval"] = (row.get("evidence_valid") or "").strip().lower()

        row["label"] = (row.get("label") or "").strip().lower()
        merged.append(row)
    return merged


def compute_group_metrics(rows: list[dict], prompt_name: str, prop_name: str) -> dict:
    n_total = len(rows)
    seen_norm = set()
    for r in rows:
        seen_norm.add((r["university_qid"].strip(), r["property"].strip(), norm_val(r["property"], r["value"])))
    n_unique_norm = len(seen_norm)
    n_duplicates = n_total - n_unique_norm

    correct_bin = [1 if r["value_correct"] == "yes" else 0 for r in rows]
    n_correct = sum(correct_bin)
    prec, prec_lo, prec_hi = bootstrap_ci(correct_bin)

    if prompt_name == "evidence":
        ev_rows = [r for r in rows if r["evidence_valid_eval"] in {"yes", "no"}]
        ev_bin = [1 if r["evidence_valid_eval"] == "yes" else 0 for r in ev_rows]
        n_ev_valid = sum(ev_bin)
        n_ev_total = len(ev_bin)
        ev_rate, ev_lo, ev_hi = bootstrap_ci(ev_bin)
        ev_str = f"{ev_rate * 100:.1f}"
        ev_ci_str = f"[{ev_lo * 100:.1f}, {ev_hi * 100:.1f}]"
    else:
        n_ev_valid, n_ev_total = 0, 0
        ev_str = "NA"
        ev_ci_str = "NA"

    n_same = sum(1 for r in rows if r["label"] == "same")
    new_rows = [r for r in rows if r["label"] in {"new", "outdated"}]
    n_new = len(new_rows)
    n_new_correct = sum(1 for r in new_rows if r["value_correct"] == "yes")

    return {
        "prompt": prompt_name,
        "property": prop_name,
        "n_extracted": n_total,
        "n_unique_norm": n_unique_norm,
        "n_duplicates": n_duplicates,
        "n_correct": n_correct,
        "precision_pct": f"{prec * 100:.1f}",
        "precision_ci95_low": f"{prec_lo * 100:.1f}",
        "precision_ci95_high": f"{prec_hi * 100:.1f}",
        "n_evidence_valid": n_ev_valid if prompt_name == "evidence" else "NA",
        "n_evidence_eval": n_ev_total if prompt_name == "evidence" else "NA",
        "evidence_supported_pct": ev_str,
        "evidence_ci95": ev_ci_str,
        "n_same_in_kg": n_same,
        "n_new_or_outdated": n_new,
        "n_new_correct": n_new_correct,
    }


def paired_mcnemar(rows: list[dict]) -> dict:
    """Paired McNemar test across unique triples (qid, property, norm_val) for basic vs. evidence."""
    by_key: dict[tuple[str, str, str], dict[str, int]] = defaultdict(dict)
    for r in rows:
        key = (r["university_qid"].strip(), r["property"].strip(), norm_val(r["property"], r["value"]))
        p = r["prompt"].strip().lower()
        val = 1 if r["value_correct"] == "yes" else 0
        by_key[key][p] = max(by_key[key].get(p, 0), val)

    n11 = n10 = n01 = n00 = 0
    for _, d in by_key.items():
        b = d.get("basic", 0)
        e = d.get("evidence", 0)
        if b == 1 and e == 1:
            n11 += 1
        elif b == 1 and e == 0:
            n10 += 1
        elif b == 0 and e == 1:
            n01 += 1
        else:
            n00 += 1
    p_val = exact_mcnemar_p(n10, n01)
    return {
        "n_unique_triples": len(by_key),
        "both_correct": n11,
        "basic_only_correct": n10,
        "evidence_only_correct": n01,
        "neither_correct": n00,
        "p_value": p_val,
    }


def make_figures(summary_rows: list[dict], fig_dir: Path, is_mock: bool) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    overall = {r["prompt"]: r for r in summary_rows if r["property"] == "ALL"}
    prompts = ["basic", "evidence"]
    labels = ["Basic", "Evidence"]

    # Single-column width (~3.3 in) readable at 300 dpi
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5})
    prefix = "[MOCK] " if is_mock else ""

    # Figure 1: Precision per prompt with 95% bootstrap CI
    fig1_path = fig_dir / ("mock_precision_ci.png" if is_mock else "extraction_precision_ci.png")
    fig, ax = plt.subplots(figsize=(3.3, 2.4), dpi=300)
    means = [float(overall[p]["precision_pct"]) for p in prompts]
    yerr_low = [means[i] - float(overall[p]["precision_ci95_low"]) for i, p in enumerate(prompts)]
    yerr_high = [float(overall[p]["precision_ci95_high"]) - means[i] for i, p in enumerate(prompts)]
    bars = ax.bar(labels, means, yerr=[yerr_low, yerr_high], capsize=4, width=0.48, color=["#4C72B0", "#55A868"], edgecolor="black", linewidth=0.6)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Correct triples (%)")
    ax.set_title(f"{prefix}Extraction precision (95% bootstrap CI)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, m + 4, f"{m:.1f}%", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)

    # Figure 2: New (new+outdated) vs Correct-new counts per prompt
    fig2_path = fig_dir / ("mock_new_counts.png" if is_mock else "extraction_new_counts.png")
    fig, ax = plt.subplots(figsize=(3.3, 2.4), dpi=300)
    new_tot = [int(overall[p]["n_new_or_outdated"]) for p in prompts]
    new_cor = [int(overall[p]["n_new_correct"]) for p in prompts]
    x = [0, 1]
    w = 0.32
    b1 = ax.bar([i - w / 2 for i in x], new_tot, width=w, label="New + outdated", color="#4C72B0", edgecolor="black", linewidth=0.6)
    b2 = ax.bar([i + w / 2 for i in x], new_cor, width=w, label="Correct new", color="#DD8452", edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Triple count")
    ax.set_ylim(0, max(new_tot + [1]) * 1.25)
    ax.set_title(f"{prefix}New vs. correct-new triples")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{int(h)}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)

    return fig1_path, fig2_path


def build_latex_table(summary_rows: list[dict], mcnemar: dict, is_mock: bool) -> str:
    overall = {r["prompt"]: r for r in summary_rows if r["property"] == "ALL"}
    b = overall["basic"]
    e = overall["evidence"]
    mock_comment = "% MOCK DATA — DO NOT USE FOR REAL RESULTS\n" if is_mock else ""
    caption_prefix = "\\textbf{[MOCK]} " if is_mock else ""
    return (
        f"{mock_comment}"
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\small\n"
        "\\begin{tabular}{lcc}\n"
        "\\toprule\n"
        "Metric & Basic & Evidence \\\\\n"
        "\\midrule\n"
        f"Extracted triples ($n$) & {b['n_extracted']} & {e['n_extracted']} \\\\\n"
        f"Duplicates (norm.) & {b['n_duplicates']} & {e['n_duplicates']} \\\\\n"
        f"Correct (\\%) [95\\% CI] & {b['precision_pct']} [{b['precision_ci95_low']}, {b['precision_ci95_high']}] & {e['precision_pct']} [{e['precision_ci95_low']}, {e['precision_ci95_high']}] \\\\\n"
        f"Evidence supported (\\%) & -- & {e['evidence_supported_pct']} {e['evidence_ci95']} \\\\\n"
        f"In Wikidata (\\texttt{{same}}) & {b['n_same_in_kg']} & {e['n_same_in_kg']} \\\\\n"
        f"New (\\texttt{{new}}+\\texttt{{outdated}}) & {b['n_new_or_outdated']} & {e['n_new_or_outdated']} \\\\\n"
        f"Correct new & {b['n_new_correct']} & {e['n_new_correct']} \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\caption{{{caption_prefix}Extraction quality for Basic vs.\\ Evidence prompts "
        f"(paired exact McNemar $p={mcnemar['p_value']:.3f}$, $n={mcnemar['n_unique_triples']}$ unique triples; indicative due to small $n$).}}\n"
        "\\label{tab:extraction_eval}\n"
        "\\end{table}\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute extraction evaluation metrics for basic vs. evidence.")
    ap.add_argument("--queue", type=Path, default=ROOT / "data" / "annotations" / "queue.csv")
    ap.add_argument("--second-pass", type=Path, default=None)
    ap.add_argument("--make-second-pass", type=Path, default=None, help="Write empty second-pass sheet and exit")
    ap.add_argument("--out-csv", type=Path, default=ROOT / "results" / "extraction_metrics.csv")
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "results" / "figures")
    ap.add_argument("--tex-out", type=Path, default=ROOT / "results" / "extraction_metrics_table.tex")
    ap.add_argument("--mock", action="store_true", help="Mark all outputs as MOCK")
    args = ap.parse_args()

    if args.make_second_pass:
        n_rows = write_second_pass_template(args.queue, args.make_second_pass)
        print(f"Wrote {n_rows} empty second-pass rows -> {args.make_second_pass}")
        return

    queue_rows = read_csv(args.queue)
    sp_rows = read_csv(args.second_pass) if (args.second_pass and args.second_pass.exists()) else None
    merged = merge_annotations(queue_rows, sp_rows)

    has_labels = any(r["label"] for r in merged)
    has_val_correct = any(r["value_correct"] for r in merged)
    if not has_labels and not has_val_correct:
        print("no labels yet")
        sys.exit(0)

    summary_rows = []
    for prompt_name in ("basic", "evidence"):
        p_rows = [r for r in merged if r["prompt"].strip().lower() == prompt_name]
        summary_rows.append(compute_group_metrics(p_rows, prompt_name, "ALL"))
        for prop_name in ("rector", "students", "qs_ranking"):
            pp_rows = [r for r in p_rows if r["property"].strip() == prop_name]
            summary_rows.append(compute_group_metrics(pp_rows, prompt_name, prop_name))

    mcnemar = paired_mcnemar(merged)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = list(summary_rows[0].keys())
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary_rows)

    fig1, fig2 = make_figures(summary_rows, args.fig_dir, args.mock)
    tex = build_latex_table(summary_rows, mcnemar, args.mock)
    args.tex_out.parent.mkdir(parents=True, exist_ok=True)
    args.tex_out.write_text(tex, encoding="utf-8")

    if args.mock:
        print("**MOCK OUTPUT — DO NOT USE FOR REAL RESULTS**")
    print(f"Wrote {len(summary_rows)} rows -> {args.out_csv}")
    print(f"Wrote figures -> {fig1}, {fig2}")
    print(f"Wrote LaTeX table -> {args.tex_out}")
    print(
        f"Paired exact McNemar test (n={mcnemar['n_unique_triples']} unique triples): "
        f"both_correct={mcnemar['both_correct']}, basic_only={mcnemar['basic_only_correct']}, "
        f"evidence_only={mcnemar['evidence_only_correct']}, neither={mcnemar['neither_correct']}, "
        f"p={mcnemar['p_value']:.4f} (Note: n is small, so results are indicative.)"
    )


if __name__ == "__main__":
    main()
