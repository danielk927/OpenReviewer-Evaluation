"""
End-to-end pipeline: compare OpenReviewer predictions vs real OpenReview scores.

Folder layout:  reviews/{VENUE}_{DECISION}_{STRATUM}_{PAPER_ID}/
                  review_01.md   – OpenReviewer generated review
                  paper.md       – paper text

Score normalisation to 1-10:
  ICLR  : native {1,3,5,6,8,10}       → identity
  ICML  : native 1-5 → 1,3,6,8,10
  NeurIPS: native 1-6 → 1,3,5,6,8,10
"""

import os, re, time, json, math
import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from sklearn.metrics import mean_absolute_error

# ── constants ───────────────────────────────────────────────────────────────

REVIEWS_DIR = "reviews"
OUTPUT_CSV  = "results.csv"
OUTPUT_PLOT = "scatter_plot.png"

API_BASE    = "https://api2.openreview.net"
RATE_LIMIT  = 0.4   # seconds between requests

ICLR_NORM   = {1: 1, 3: 3, 5: 5, 6: 6, 8: 8, 10: 10}   # identity
ICML_NORM   = {1: 1, 2: 3, 3: 6, 4: 8,  5: 10}
NEURIPS_NORM= {1: 1, 2: 3, 3: 5, 4: 6,  5: 8, 6: 10}

VENUE_NORM  = {
    "ICLR":    ICLR_NORM,
    "ICML":    ICML_NORM,
    "NeurIPS": NEURIPS_NORM,
}

# Stratum label extracted from folder name
STRATA_ORDER = ["oral", "spotlight", "poster", "reject"]
STRATA_COLORS= {
    "oral":      "#d62728",
    "spotlight": "#ff7f0e",
    "poster":    "#2ca02c",
    "reject":    "#7f7f7f",
}
VENUE_MARKERS = {"ICLR": "o", "ICML": "s", "NeurIPS": "^"}

# ── helpers ──────────────────────────────────────────────────────────────────

def parse_folder(folder_name: str):
    """
    Parse 'ICLR2025_Accept_oral_1pXzC30ry5' into
    (venue='ICLR', year='2025', decision='Accept', stratum='oral', paper_id='1pXzC30ry5')
    and 'ICLR2025_Reject_NXnNiT0fdp' into (... stratum='reject' ...)
    """
    m = re.match(
        r'^(ICLR|ICML|NeurIPS)(\d{4})_(Accept|Reject)(?:_(oral|spotlight|poster))?_(.+)$',
        folder_name
    )
    if not m:
        return None
    venue, year, decision, stratum, paper_id = m.groups()
    if stratum is None:
        stratum = "reject"
    return dict(venue=venue, year=int(year), decision=decision,
                stratum=stratum.lower(), paper_id=paper_id)


def extract_score(text: str, heading: str) -> float | None:
    """
    Extract numeric value after a markdown heading like '## Rating'.
    Returns float or None if missing.
    """
    pattern = rf'##\s+{re.escape(heading)}\s*\n\s*(\d+(?:\.\d+)?)'
    m = re.search(pattern, text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def parse_review_file(path: str) -> dict:
    """
    Read review_01.md and return extracted scores plus a review_status field.

    review_status values
    --------------------
    "complete"        – ## Rating heading found and parsed
    "missing_rating"  – ## Soundness/Presentation/Contribution present but
                        ## Rating absent (generation stopped before final block)
    "truncated"       – Only ## Overall Summary / ## Segment-by-Segment Analysis
                        headings exist; generation never reached the score block
    "file_missing"    – review_01.md not found
    """
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        return {"review_status": "file_missing"}

    soundness    = extract_score(text, "Soundness")
    presentation = extract_score(text, "Presentation")
    contribution = extract_score(text, "Contribution")
    rating       = extract_score(text, "Rating")

    # Determine generation completeness from which ## headings are present
    has_score_headings = bool(re.search(r'^##\s+(Soundness|Presentation|Contribution)',
                                        text, re.MULTILINE | re.IGNORECASE))
    if rating is not None:
        status = "complete"
    elif has_score_headings:
        # Sub-scores exist but ## Rating was never written
        status = "missing_rating"
    else:
        # No score section at all – generation truncated inside Segment-by-Segment Analysis
        status = "truncated"

    return {
        "or_soundness":    soundness,
        "or_presentation": presentation,
        "or_contribution": contribution,
        "or_rating":       rating,
        "review_status":   status,
    }


def normalize_score(raw: float | None, venue: str) -> float | None:
    """Normalize a raw venue score to 1-10 using the prescribed mapping."""
    if raw is None or math.isnan(raw):
        return None
    table = VENUE_NORM.get(venue, {})
    key = int(round(raw))
    return float(table.get(key, raw))  # fall back to raw if not in table


# ── OpenReview API ──────────────────────────────────────────────────────────

_session = requests.Session()
_session.headers.update({"User-Agent": "OpenReviewerEval/1.0"})

def fetch_notes(paper_id: str) -> list[dict]:
    """Fetch all notes for a forum (paper)."""
    url = f"{API_BASE}/notes"
    params = {"forum": paper_id, "limit": 1000}
    try:
        r = _session.get(url, params=params, timeout=15)
        r.raise_for_status()
        return r.json().get("notes", [])
    except Exception as e:
        print(f"    [API error] {paper_id}: {e}")
        return []


def get_review_scores(paper_id: str, venue: str) -> dict:
    """
    Fetch all Official_Review notes and return averaged scores.
    Returns dict with keys: api_rating, api_soundness, api_presentation,
                             api_contribution, n_reviewers
    """
    notes = fetch_notes(paper_id)

    ratings, soundnesses, presentations, contributions = [], [], [], []

    for note in notes:
        invitations = note.get("invitations") or []
        inv = invitations[0] if invitations else ""
        content = note.get("content", {})

        is_review = (
            "Official_Review" in inv
            and "Rebuttal" not in inv
            and "Acknowledgement" not in inv
            and "Comment" not in inv
        )
        if not is_review:
            continue

        # ── Rating field by venue ────────────────────────────────────────
        if venue == "ICML":
            r = content.get("overall_recommendation", {}).get("value")
        else:
            r = content.get("rating", {}).get("value")

        # ── Sub-scores (not always present) ─────────────────────────────
        s = content.get("soundness", {}).get("value") if isinstance(content.get("soundness"), dict) else None
        p = content.get("presentation", {}).get("value") if isinstance(content.get("presentation"), dict) else None
        c = content.get("contribution", {}).get("value") if isinstance(content.get("contribution"), dict) else None

        if r is not None:
            try:
                ratings.append(float(r))
            except (TypeError, ValueError):
                pass
        if s is not None:
            try:
                soundnesses.append(float(s))
            except (TypeError, ValueError):
                pass
        if p is not None:
            try:
                presentations.append(float(p))
            except (TypeError, ValueError):
                pass
        if c is not None:
            try:
                contributions.append(float(c))
            except (TypeError, ValueError):
                pass

    def mean_or_none(lst):
        return float(np.mean(lst)) if lst else None

    return {
        "api_rating":       mean_or_none(ratings),
        "api_soundness":    mean_or_none(soundnesses),
        "api_presentation": mean_or_none(presentations),
        "api_contribution": mean_or_none(contributions),
        "n_reviewers":      len(ratings),
    }


# ── main pipeline ─────────────────────────────────────────────────────────────

def main():
    folders = sorted(os.listdir(REVIEWS_DIR))
    valid_folders = []
    for f in folders:
        meta = parse_folder(f)
        if meta:
            valid_folders.append((f, meta))

    print(f"Found {len(valid_folders)} valid paper folders.\n")

    rows = []
    for idx, (folder, meta) in enumerate(valid_folders):
        venue     = meta["venue"]
        paper_id  = meta["paper_id"]
        stratum   = meta["stratum"]

        print(f"[{idx+1:3d}/{len(valid_folders)}] {folder}")

        # 1. Extract OpenReviewer scores
        review_path = os.path.join(REVIEWS_DIR, folder, "review_01.md")
        or_scores   = parse_review_file(review_path)

        # 2. Fetch real scores from API
        time.sleep(RATE_LIMIT)
        api_scores  = get_review_scores(paper_id, venue)
        status = or_scores.get("review_status", "?")
        status_tag = "" if status == "complete" else f"  [REVIEW:{status.upper()}]"
        print(f"         OR rating={or_scores.get('or_rating')}  "
              f"API avg={api_scores.get('api_rating')}  "
              f"n_rev={api_scores.get('n_reviewers')}{status_tag}")

        # 3. Normalize all scores to 1-10
        # OR scores are always ICLR-scale (1,3,5,6,8,10) regardless of venue — no normalization
        or_rating_norm  = or_scores.get("or_rating")
        api_rating_norm = normalize_score(api_scores.get("api_rating"), venue)

        row = {
            "folder":            folder,
            "venue":             meta["venue"],
            "year":              meta["year"],
            "decision":          meta["decision"],
            "stratum":           stratum,
            "paper_id":          paper_id,
            # Raw OpenReviewer scores
            "or_soundness":      or_scores.get("or_soundness"),
            "or_presentation":   or_scores.get("or_presentation"),
            "or_contribution":   or_scores.get("or_contribution"),
            "or_rating_raw":     or_scores.get("or_rating"),
            "or_rating_norm":    or_rating_norm,
            # Raw API scores
            "api_rating_raw":    api_scores.get("api_rating"),
            "api_soundness":     api_scores.get("api_soundness"),
            "api_presentation":  api_scores.get("api_presentation"),
            "api_contribution":  api_scores.get("api_contribution"),
            "n_reviewers":       api_scores.get("n_reviewers"),
            # Normalized API rating
            "api_rating_norm":   api_rating_norm,
            # Generation completeness flag
            "review_status":     or_scores.get("review_status", "unknown"),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows to {OUTPUT_CSV}")

    # ── Review status summary ─────────────────────────────────────────────────
    status_counts = df["review_status"].value_counts()
    print("\n=== Review Status Summary ===")
    for status, count in status_counts.items():
        print(f"  {status:<16}: {count}")
    truncated = df[df["review_status"] != "complete"]["folder"].tolist()
    if truncated:
        print(f"\n  Incomplete files ({len(truncated)}):")
        for f in truncated:
            print(f"    {f}")

    # ── Metrics ──────────────────────────────────────────────────────────────
    valid = df.dropna(subset=["or_rating_norm", "api_rating_norm"])
    print(f"\n=== Overall Metrics (n={len(valid)}) ===")

    r, p = stats.pearsonr(valid["or_rating_norm"], valid["api_rating_norm"])
    rho, _= stats.spearmanr(valid["or_rating_norm"], valid["api_rating_norm"])
    mae   = mean_absolute_error(valid["api_rating_norm"], valid["or_rating_norm"])
    rmse  = math.sqrt(np.mean((valid["or_rating_norm"] - valid["api_rating_norm"])**2))
    # Accuracy within ±1 point
    acc1  = (abs(valid["or_rating_norm"] - valid["api_rating_norm"]) <= 1).mean()
    print(f"  Pearson r    = {r:.4f}  (p={p:.4g})")
    print(f"  Spearman rho = {rho:.4f}")
    print(f"  MAE          = {mae:.4f}")
    print(f"  RMSE         = {rmse:.4f}")
    print(f"  Acc (±1pt)   = {acc1*100:.1f}%")

    print("\n=== Per-stratum Metrics ===")
    for stratum in STRATA_ORDER:
        sub = valid[valid["stratum"] == stratum]
        if len(sub) < 3:
            continue
        r_s, _   = stats.pearsonr(sub["or_rating_norm"], sub["api_rating_norm"])
        mae_s    = mean_absolute_error(sub["api_rating_norm"], sub["or_rating_norm"])
        print(f"  {stratum:<12} n={len(sub):3d}  r={r_s:.3f}  MAE={mae_s:.3f}")

    print("\n=== Per-venue Metrics ===")
    for venue in ["ICLR", "ICML", "NeurIPS"]:
        sub = valid[valid["venue"] == venue]
        if len(sub) < 3:
            continue
        r_v, _   = stats.pearsonr(sub["or_rating_norm"], sub["api_rating_norm"])
        mae_v    = mean_absolute_error(sub["api_rating_norm"], sub["or_rating_norm"])
        print(f"  {venue:<10} n={len(sub):3d}  r={r_v:.3f}  MAE={mae_v:.3f}")

    # ── Scatter plot ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    fig.suptitle("OpenReviewer Predicted Rating vs. Real Reviewer Rating (Normalised 1–10)",
                 fontsize=14, y=1.01)

    for ax, venue in zip(axes, ["ICLR", "ICML", "NeurIPS"]):
        sub_v = valid[valid["venue"] == venue]
        for stratum in STRATA_ORDER:
            sub = sub_v[sub_v["stratum"] == stratum]
            if sub.empty:
                continue
            ax.scatter(
                sub["api_rating_norm"],
                sub["or_rating_norm"],
                c=STRATA_COLORS[stratum],
                marker=VENUE_MARKERS[venue],
                s=70, alpha=0.75, edgecolors="white", linewidths=0.4,
                label=stratum,
            )

        # identity line
        ax.plot([1, 10], [1, 10], "k--", linewidth=0.8, alpha=0.5)

        # regression line
        if len(sub_v) >= 2:
            m, b = np.polyfit(sub_v["api_rating_norm"], sub_v["or_rating_norm"], 1)
            xs = np.linspace(sub_v["api_rating_norm"].min(), sub_v["api_rating_norm"].max(), 50)
            ax.plot(xs, m*xs + b, color="steelblue", linewidth=1.5, alpha=0.85)
            rv, _ = stats.pearsonr(sub_v["or_rating_norm"], sub_v["api_rating_norm"])
            mae_v = mean_absolute_error(sub_v["api_rating_norm"], sub_v["or_rating_norm"])
            ax.set_title(f"{venue}2025\n(r={rv:.2f}, MAE={mae_v:.2f})", fontsize=11)
        else:
            ax.set_title(venue, fontsize=11)

        ax.set_xlabel("Real Reviewer Rating (norm)", fontsize=10)
        ax.set_ylabel("OpenReviewer Rating (norm)", fontsize=10)
        ax.set_xlim(0.5, 10.5)
        ax.set_ylim(0.5, 10.5)
        ax.set_xticks([1, 3, 5, 6, 8, 10])
        ax.set_yticks([1, 3, 5, 6, 8, 10])
        ax.grid(True, alpha=0.25)

    # shared legend
    legend_handles = [
        mpatches.Patch(color=STRATA_COLORS[s], label=s.capitalize())
        for s in STRATA_ORDER
    ]
    fig.legend(handles=legend_handles, title="Stratum",
               loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=9)

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight")
    print(f"\nSaved scatter plot to {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
