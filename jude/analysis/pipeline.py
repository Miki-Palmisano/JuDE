"""Analyse scores, gains and agreement for individual judges and the jury."""

# Enables modern type annotations (e.g. `str | Path`, `list[str]`) on older Python versions too.
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..config import RunConfig
from ..runner import load_run_records
from .stats_utils import bootstrap_ci, gini_mean_difference, summarize
from .tables import to_frames

# Name of the "virtual judge" representing the mean of all real judges.
JURY = "jury"
# Dimensions on which the gain (second - first) is computed.
GAIN_DIMS = ("mean", "temporal", "central", "language")
# Dimensions on which agreement between judges is measured (subset of the above).
AGREEMENT_DIMS = ("mean", "temporal")

# =============================================================================
# 2. FORMATTING HELPERS FOR THE MARKDOWN REPORT
# =============================================================================

def _fmt(v) -> str:
    """
    Format a value for a markdown table: floats with 2 decimals, missing values as "-".
    :param v: value of a cell
    :return: the text to show
    """
    # Missing values (None or NaN) -> dash, so the table stays readable.
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"

    # Floats are rounded to 2 decimals; everything else (ints, strings,
    # categories) is converted to text as is.
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def _md(df: pd.DataFrame) -> str:
    """
    Convert a DataFrame to a markdown table (used for report.md), without extra dependencies.
    :param df: table to convert
    :return: the table as markdown text
    """
    cols = list(df.columns)

    # First line: header "| col1 | col2 | ... |"
    # Second line: separator "|---|---|...|" required by Markdown syntax.
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]

    # One Markdown line per DataFrame row, each cell formatted by _fmt.
    lines += ["| " + " | ".join(_fmt(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(lines) + "\n"

# =============================================================================
# 3. REPEATABILITY WITHIN JUDGES AND AGREEMENT BETWEEN JUDGES
# =============================================================================

def _repeatability(long: pd.DataFrame, h: float) -> pd.DataFrame:
    """Measure numerical stability within each judge, system and dimension."""
    keys = ["judge", "system", "dimension"]
    groups = keys + ["pair_id", "order"]
    # A repetition counts only once. Never compare scores from different orders.
    scores = long.drop_duplicates(groups + ["rep"])
    gmd = scores.groupby(groups, sort=False)["score"].agg(gini_mean_difference)

    # Count and average valid groups equally, irrespective of how many reps survived.
    table = gmd.groupby(level=keys, sort=False).agg(n_valid="count", gmd="mean").reset_index()
    table["h"] = h
    table["repeatability_score"] = 10 * np.exp2(-table["gmd"] / h)
    return table


def _agreement(
        gains: pd.DataFrame,
        judges: list[str]
) -> pd.DataFrame:
    """
    Measure how much the judges agree, for each pair of judges and for the dimensions in
    ``AGREEMENT_DIMS`` (mean and temporal). A pair of judges is reported only if they share at
    least 3 pairs with a valid gain. The jury is not included.
    :param gains: per-pair gains, with columns ``pair_id``, ``judge``, ``dimension``, ``gain``
    :param judges: names of the judges to compare
    :return: one row per dimension and pair of judges, with ``n`` (common pairs), ``spearman``
             (rank correlation of the gains, NaN if a judge gives constant gains),
             ``sign_agreement`` (share of pairs where both gains have the same sign) and
             ``mean_gain_a`` / ``mean_gain_b`` (mean gain of each judge)
    """
    rows = []
    for dim in AGREEMENT_DIMS:
        # Keep the current dimension and real judges only (the jury is excluded
        # because it is the mean of the judges: agreement with them would be inflated).
        # The pivot yields: rows = pair_id, columns = judge, values = gain.
        w = gains[(gains["dimension"] == dim) & gains["judge"].isin(judges)].pivot(
            index="pair_id", columns="judge", values="gain")

        # All unordered pairs of judges (a, b), without repetition.
        for a, b in itertools.combinations(judges, 2):
            # A judge may have no data for this dimension: skip.
            if a not in w or b not in w:
                continue
            # Keep only the pairs (pair_id) rated by both judges.
            x = w[[a, b]].dropna()

            # With fewer than 3 common pairs the metrics are meaningless.
            if len(x) < 3:
                continue

            # Spearman (rank) correlation: computed only if both judges have
            # non-constant gains, otherwise it is undefined -> NaN.
            rho = stats.spearmanr(x[a], x[b])[0] if x[a].nunique() > 1 and x[b].nunique() > 1 else np.nan
            rows.append({"dimension": dim, "judge_a": a, "judge_b": b, "n": len(x),
                            "spearman": float(rho),

                            # Share of pairs where both gains have the same sign
                            # (i.e. the judges agree on which system is better).
                            "sign_agreement": float((np.sign(x[a]) == np.sign(x[b])).mean()),

                            # Mean gain of each judge over the common pairs.
                            "mean_gain_a": float(x[a].mean()), "mean_gain_b": float(x[b].mean())})

    # Explicit columns: even if `rows` is empty the DataFrame has the right schema.
    return pd.DataFrame(rows, columns=["dimension", "judge_a", "judge_b", "n", "spearman",
                                       "sign_agreement", "mean_gain_a", "mean_gain_b"])

# =============================================================================
# 4. JUDGES' FLAGS
# =============================================================================

def _flags(flags: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Summarise the warnings reported by the judges in the final JSON.
    :param flags: one row per report and call, with ``judge``, ``system``, ``position``,
                  contradictions, leakage and the two comparison fields
    :return: a tuple of three tables:
             - per judge and label: ``n_reports``, total ``major_contradictions`` and ``leakage_pct``
               (percentage among reports with a known leakage flag);
             - one vote table per comparison field, counted once per call
    """
    # Table 1: per judge and system
    #   - n_reports: number of reports rated
    #   - major_contradictions: total major contradictions flagged
    # Missing leakage flags are excluded from the denominator.
    summ = (flags.groupby(["judge", "system"])
            .agg(n_reports=("pair_id", "size"), major_contradictions=("major_contradictions", "sum"))
            .reset_index())

    # Use one row per call and keep missing votes distinct from an explicit "N/A".
    calls = flags.loc[flags["position"] == "A", ["judge", "better_overall", "better_temporal_analysis"]]
    calls = calls.fillna("n/a")
    votes = calls.groupby(["judge", "better_overall"]).size().rename("count").reset_index()
    temporal_votes = calls.groupby(["judge", "better_temporal_analysis"]).size().rename("count").reset_index()
    return summ, votes, temporal_votes

# =============================================================================
# 5. MAIN FUNCTION
# =============================================================================


def analyze(
        out_dir: str | Path,
        cfg: RunConfig | None = None,
        judges: list[str] | None = None,
        *,
        h: float | None = None
) -> dict:
    """
    Analyse a results folder (local, no calls to the models, no tokens used). For each pair, judge
    and label it averages the scores over presentation orders and repetitions, adds the jury (plain
    mean of the judges), computes the gain ``second - first`` and its statistics, the agreement
    between judges and the judges' flags. Writes report.md and the CSV tables into the folder.
    :param out_dir: results folder created by ``Evaluator.evaluate``
    :param cfg: run options; if None they are read from ``config.json`` in the folder
    :param judges: judge names; if None they are read from ``config.json``
    :param h: positive, finite Repeatability Score scale, overriding the saved value (default 1.0)
    :return: dict of DataFrames:
             ``scores`` (per pair, judge or jury and label, one column per gain dimension),
             ``summary`` (number of pairs and average of the per-pair means),
             ``gain_stats`` (gain statistics and JuDE Score per judge and dimension, with jury bootstrap
             intervals for the mean gain and JuDE Score),
             ``repeatability`` (valid group count, mean GMD, h and RS per judge, system and dimension),
             ``agreement`` (agreement between judges),
             ``flags`` (contradictions and leakage), ``votes`` (``better_overall`` counts),
             and ``temporal_votes`` (``better_temporal_analysis`` counts)
    :raises RuntimeError: if the folder has no successful calls
    """
    # ---------------------------------------------------------------------
    # 5a. Configuration and record loading
    # ---------------------------------------------------------------------
    out = Path(out_dir)

    # If options or judges are not passed explicitly, read them from the
    # config.json saved in the folder at evaluation time.
    if cfg is None or judges is None:
        meta = json.loads((out / "config.json").read_text(encoding="utf-8"))
        cfg = cfg or RunConfig.model_validate(meta["options"])
        judges = judges or [j["name"] for j in meta["judges"]]

    if h is not None:
        cfg = RunConfig.model_validate({**cfg.model_dump(), "h": h})

    # Load successful calls only.
    records = load_run_records(out)
    if not records:
        raise RuntimeError(f"no successful records under {out / 'runs'}")

    # ---------------------------------------------------------------------
    # 5b. Mean scores per pair, judge and system + jury
    # ---------------------------------------------------------------------
    # `long`: one score per row (pair_id, judge, system, dimension, score, ...)
    # `flags`: the judges' warnings (contradictions, leakage, verdict).
    long, flags = to_frames(records, cfg.labels)
    # Keep corrected responses in the other statistics, but compare only identical inputs for RS.
    corrected = long.pop("prompt_corrected")
    rs_scores = long.assign(score=long["score"].mask(corrected)) if corrected.any() else long
    repeatability = _repeatability(rs_scores, cfg.h)

    # Keep only judges actually present in the data (preserving config order).
    judges = [j for j in judges if j in set(long["judge"])]

    # Restrict to the dimensions of interest.
    d = long[long["dimension"].isin(GAIN_DIMS)]

    # Average scores over presentation orders and repetitions; then `unstack`
    # moves each dimension into its own column.
    # `reindex` ensures all columns exist and follow the GAIN_DIMS order.
    per_judge = (d.groupby(["pair_id", "judge", "system", "dimension"])["score"].mean()
                 .unstack("dimension").reindex(columns=list(GAIN_DIMS)).reset_index())

    # Jury: plain (equal-weight) mean of the judges for each pair and system.
    jury = per_judge.groupby(["pair_id", "system"], as_index=False)[list(GAIN_DIMS)].mean()
    jury["judge"] = JURY

    # The jury is appended as if it were another judge
    # (same columns in the same order as per_judge).
    scores = pd.concat([per_judge, jury[per_judge.columns]], ignore_index=True)

    # ---------------------------------------------------------------------
    # 5c. Gain per pair = second - first
    # ---------------------------------------------------------------------
    first, second = cfg.labels

    # For each dimension: pivot with systems as columns, take second - first,
    # back to long format with a `dimension` column and concatenate the tables.
    # Gain > 0 => the second system is rated better.
    gains = pd.concat([
        (scores.pivot(index=["pair_id", "judge"], columns="system", values=dim)
         .pipe(lambda w: (w[second] - w[first]).rename("gain")).reset_index().assign(dimension=dim))
        for dim in GAIN_DIMS], ignore_index=True)

    # ---------------------------------------------------------------------
    # 5d. Gain statistics per judge and dimension
    # ---------------------------------------------------------------------
    rows = []
    for (j, dim), g in gains.groupby(["judge", "dimension"]):
        # Both intervals use the same resampled pairs, for the jury only.
        lo = hi = js_lo = js_hi = np.nan
        if j == JURY:
            lo, hi, js_lo, js_hi = bootstrap_ci(g["gain"], cfg.bootstrap, cfg.alpha, cfg.seed,
                                                include_jude=True)

        # Compute the JuDE Score from each group's gains, including the jury's own gains.
        rows.append({"judge": j, "dimension": dim, **summarize(g["gain"], cfg.alpha),
                     "ci_low_boot": lo, "ci_high_boot": hi,
                     "js_ci_low_boot": js_lo, "js_ci_high_boot": js_hi})
    gain_stats = pd.DataFrame(rows)

    # ---------------------------------------------------------------------
    # 5e. Agreement between judges and flags
    # ---------------------------------------------------------------------
    agreement = _agreement(gains, judges)
    flag_summary, votes, temporal_votes = _flags(flags)

    # ---------------------------------------------------------------------
    # 5f. Readable, stable ordering of the tables
    # ---------------------------------------------------------------------
    # Ordered categorical types: judges in config order with the jury last,
    # systems in label order (first, second).
    order = pd.CategoricalDtype(judges + [JURY], ordered=True)
    sys_order = pd.CategoricalDtype(list(cfg.labels), ordered=True)
    scores["judge"] = scores["judge"].astype(order)
    scores["system"] = scores["system"].astype(sys_order)
    scores = scores.sort_values(["pair_id", "judge", "system"]).reset_index(drop=True)

    gain_stats["judge"] = gain_stats["judge"].astype(order)

    # Sort dimensions in descending alphabetical order within each judge.
    gain_stats = gain_stats.sort_values(["judge", "dimension"], ascending=[True, False]).reset_index(drop=True)
    gains["judge"] = gains["judge"].astype(order)
    gains = gains.sort_values(["pair_id", "judge", "dimension"]).reset_index(drop=True)

    # ---------------------------------------------------------------------
    # 5g. Summary: mean over all pairs
    # ---------------------------------------------------------------------
    # `observed=True` avoids rows for category combinations absent from the data.
    summary = (scores.groupby(["judge", "system"], observed=True)
               .agg(n_pairs=("pair_id", "nunique"), mean=("mean", "mean"))
               .reset_index())

    # ---------------------------------------------------------------------
    # 5h. Write the CSV files
    # ---------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "scores_long.csv", index=False)  # raw scores, long format
    scores.to_csv(out / "scores.csv", index=False)  # means per pair/judge/system
    summary.to_csv(out / "summary.csv", index=False)  # means over all pairs
    gains.to_csv(out / "pair_gains.csv", index=False)  # gain per pair
    gain_stats.to_csv(out / "gain_stats.csv", index=False)  # gain statistics
    repeatability.to_csv(out / "repeatability.csv", index=False)
    agreement.to_csv(out / "agreement.csv", index=False)  # agreement between judges
    flags.to_csv(out / "flags.csv", index=False)  # raw flags
    flag_summary.to_csv(out / "flags_summary.csv", index=False)  # summarised flags

    # ---------------------------------------------------------------------
    # 5i. Write the Markdown report
    # ---------------------------------------------------------------------
    # Keep numeric bounds in the CSV and show one compact interval in Markdown.
    js_interval = f"JS bootstrap {100 * (1 - cfg.alpha):g}%"
    report_gains = gain_stats.copy()
    report_gains[js_interval] = [
        f"[{lo:.2f}, {hi:.2f}]" if pd.notna(lo) else "-"
        for lo, hi in zip(gain_stats["js_ci_low_boot"], gain_stats["js_ci_high_boot"])
    ]
    (out / "report.md").write_text(
        # Header with general information about the run
        "# Report\n\n"
        f"- records: {len(records)} | judges: {', '.join(judges)} | labels: {cfg.labels[0]}, {cfg.labels[1]}\n"
        "- scores are averaged over presentation orders and repetitions; "
        f"`{JURY}` is the mean of the judges' scores (equal weights)\n"
        "- `mean` is the arithmetic mean of the available dimension scores\n\n"
        
        # Section 1: averages over pairs
        "## Average over pairs\n\n" + _md(summary)

        # Section 2: gain statistics, with a legend for the columns
        + f"\n## Gain per pair ({second} - {first})\n\n"
        + _md(report_gains[["judge", "dimension", "n", "mean_gain", "sd", "se", "ci_low", "ci_high",
                            "dz", "prob_pos", "sign_p", "discordant", "jude_score", js_interval,
                            "ci_low_boot", "ci_high_boot"]])
        + "\n`ci_low` and `ci_high` give the t interval for the mean gain. "
        "`dz` = mean/sd. `prob_pos` counts ties as half a win. `sign_p` is the two-sided sign-test p-value.\n"
        f"\nFor the jury, {cfg.bootstrap} resamples of report pairs give percentile intervals for "
        "the mean gain (`ci_low_boot`, `ci_high_boot`) and the JuDE Score (`JS bootstrap`). "
        "The latter shows how sensitive the score is to the choice of pairs.\n"
        f"\n`jude_score` (JuDE Score, −10 to +10) favours {second} when positive and {first} when negative. "
        "`discordant` is True when the mean gain and the majority of wins favour opposite systems. "
        "The score is zero in that case, when mean_gain is zero or when sign_p is 1. "
        "It requires at least two valid pairs.\n\n"
          
        # Section 3: repeatability of each judge on identical inputs
        "## Repeatability Score (RS)\n\n"
        f"RS = 10 × 2^(−GMD / h), with h = {cfg.h}. Identical scores give 10. "
        "Each pair and order with at least two valid scores on the original prompt counts once in `n_valid`. "
        "`gmd` averages the within-group absolute differences in score points.\n\n"
        + (_md(repeatability.drop(columns="h")) if repeatability["n_valid"].any() else
           f"Unavailable (reps={cfg.reps}). No group has two valid repetitions.\n")
        + "\nFull results in `repeatability.csv`.\n"

        # Section 4: agreement between judges (or a message if there is not enough data)
        + "\n## Agreement between judges (gain per pair)\n\n"
        + (_md(agreement) if len(agreement) else "not enough judges or pairs (needs 2 judges, 3 pairs)\n")

        # Section 5: flags and votes
        + "\n## Judges' flags\n\n" + _md(flag_summary)
        + "\n`better_overall` votes per judge:\n\n" + _md(votes)
        + "\n`better_temporal_analysis` votes per judge:\n\n" + _md(temporal_votes)

        # Pointers to the detailed CSV files
        + "\nPer-pair scores: `scores.csv`, per-pair gains: `pair_gains.csv`, raw flags: `flags.csv`.\n",
        encoding="utf-8")

    # ---------------------------------------------------------------------
    # 5j. Return value: the main DataFrames, for use in a notebook or other code
    # ---------------------------------------------------------------------
    return {"scores": scores, "summary": summary, "gain_stats": gain_stats, "repeatability": repeatability,
            "agreement": agreement, "flags": flag_summary, "votes": votes,
            "temporal_votes": temporal_votes}
