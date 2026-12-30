"""Build the exploratory sign supplement from matched, centered coefficients."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.pdfgen.canvas import Canvas

from build import (DATA, HERE, GROUPS, METHODS, PROFILES, SCHEMES, SETTINGS,
                   COS, LEAK, add, checked_map, draw_map, fmt, key, note, pages,
                   pairs, pct, render, setting_name, sheet, sub, subset, table)

CUTOFFS = (0, 1, 5)
INDEX = ["samples", "draws", "profile", "scheme", "simulation", "method"]
STEM = "supplement-sign-recovery"


def count_signs():
    """Recalculate counts on shared successes only. No negative region means NA."""
    parts = []
    with (np.load(HERE / "atlas-maps.npz", allow_pickle=False) as targets,
          np.load(HERE / "sign-inputs.npz", allow_pickle=False) as inputs):
        for t, d in SETTINGS:
            fits = subset(t, d)
            matched = pairs(fits)
            for profile, scheme in GROUPS:
                a = targets[profile]
                effects = a[a != 0]
                ids = matched.loc[profile, scheme].index
                for method in METHODS:
                    name = f"{t}_{d}_{profile}_{scheme}_{method}"
                    data = inputs[name]
                    np.testing.assert_array_equal(data[:, 0], ids)
                    peak, values = data[:, 1:2], data[:, 2:]
                    if (values.shape[1] != len(effects) or not np.isfinite(data).all()
                            or (abs(values) > peak).any()):
                        raise ValueError(f"Invalid centered coefficients for {name}")
                    # Cross-check saved sector order and centering against whole-court
                    # cosine. The norm on the target is sqrt(1 - L) of the full norm.
                    ref = fits.loc[profile, scheme, method].loc[ids]
                    norms = np.linalg.norm(values, axis=1) * np.linalg.norm(effects)
                    inside = np.divide(values @ effects, norms, out=np.zeros_like(norms),
                                       where=norms > 0)
                    cosine = inside * np.sqrt(np.maximum(0, 1 - ref[LEAK].to_numpy()))
                    np.testing.assert_allclose(cosine, ref[COS], atol=2e-8, err_msg=name)
                    rows = pd.DataFrame(dict(samples=t, draws=d, profile=profile,
                                             scheme=scheme, simulation=ids, method=method))
                    for label, sign in [("positive", 1), ("negative", -1)]:
                        region = values[:, sign * effects > 0] * sign
                        rows[label + "_sectors"] = region.shape[1]
                        for cut in CUTOFFS:
                            counts = (region > (cut / 100) * peak).sum(axis=1)
                            rows[f"{label}_correct_{cut}pct"] = counts if region.size else np.nan
                    parts.append(rows)
    result = pd.concat(parts).set_index(INDEX).sort_index()
    if not result.index.is_unique or len(result) != 2 * 2687:
        raise ValueError("Expected two fits for each published matched repetition")
    return result.astype("Int64")


def compare(counts, t, d, profile, scheme, region, cut=0):
    frame = counts.loc[t, d, profile, scheme]
    values = frame[f"{region}_correct_{cut}pct"].unstack("method")
    q, s = values.qut, values.splines
    return [len(values), q.median(), s.median(), (q - s).median()]


def number(x):
    return f"{x:g}"


def rows_for(counts, profile, region):
    for s in SCHEMES:
        for t, d in SETTINGS:
            yield [s, setting_name(t, d)], [compare(counts, t, d, profile, s, region, k)
                                            for k in CUTOFFS]


def draw_example(canvas, counts, t, d, scheme, selections, maps):
    """Validate examples against both the attempt metrics and the sign counts."""
    fits = subset(t, d)
    with np.load(HERE / "atlas-maps.npz", allow_pickle=False) as targets:
        target = targets["perimeter"]
    draw_map(canvas, 1, target, target)
    records = []
    for x, m, (i, name) in zip((153, 305), METHODS, selections, strict=True):
        row = fits.loc["perimeter", scheme, m, i]
        v = checked_map(maps[name], target, row[COS], row[LEAK])
        scores = counts.loc[t, d, "perimeter", scheme, i, m]
        pos = int((v[target > 0] > 0).sum())
        neg = int((v[target < 0] < 0).sum())
        if (pos, neg) != (scores.positive_correct_0pct, scores.negative_correct_0pct):
            raise ValueError(f"Wrong sign counts for {name}")
        draw_map(canvas, x, v, target, mark_errors=True)
        records.append([METHODS[m], f"{i:03d}", f"{pos}/38", f"{neg}/16",
                        fmt(row.score), pct(row[LEAK])])
    page = canvas.getPageNumber()
    canvas.showPage()
    return page, records


def introduction(canvas, counts):
    sheet("Sign recovery in the perimeter profile")
    add("A map can recover the negative center while assigning the wrong sign to the "
        "positive perimeter. This exploratory analysis separates the two regions. "
        "The primary recovery score and all original fits stay unchanged.")
    sub("A worked example at the 25th percentile")
    add("Uniform sampling, 50 tracking samples and 500 possession draws. Each method "
        "contributes the fit nearest its own 25th percentile of recovery among 95 matched "
        "repetitions. The examples have different IDs.")
    index = pd.read_csv(DATA / "recovery-quantiles.csv")
    example = index.query("samples == 50 and draws == 500 and profile == 'perimeter' "
                          "and scheme == 'Uniform' and percentile == 25").set_index("method")
    choices = []
    for m in METHODS:
        i = int(example.loc[m, "simulation"])
        choices.append((i, f"50_500_perimeter_Uniform_{i:03d}_{m}"))
    with np.load(HERE / "recovery-quantiles.npz", allow_pickle=False) as maps:
        page, rows = draw_example(canvas, counts, 50, 500, "Uniform", choices, maps)
    add(r"{\sffamily\small\bfseries\triplet{Planted target}{QUT}{Spline}}")
    add(rf"\includegraphics[width=\linewidth,page={page}]{{recovery.pdf}}")
    note(r"Solid lines enclose positive sectors. Dashes enclose negative sectors. "
         r"An $\times$ marks a missed sign. Red and blue show positive and negative "
         r"values relative to each map's own peak. The upper edge is the high-$y$ side.")
    table(["Method", "ID", "Positive", "Negative", "Recovery", "Leakage"], rows)
    key(r"QUT recovers the sign of all 16 center sectors but only 10 of the 38 perimeter "
        r"sectors in this example. The spline gets more signs right on the perimeter, "
        r"yet 97.3\% of its squared signal lies outside both regions.")
    i = choices[0][0]
    paired = counts.loc[50, 500, "perimeter", "Uniform", i, "splines"]
    fit = subset(50, 500).loc["perimeter", "Uniform", "splines", i]
    add(rf"\textbf{{Same repetition.}} On ID {i:03d}, the spline recovers "
        f"{paired.positive_correct_0pct}/38 perimeter signs and "
        f"{paired.negative_correct_0pct}/16 center signs. Its recovery score is "
        f"{fmt(fit.score)} and its leakage is {pct(fit[LEAK])}.")
    sub("How a sector earns credit")
    add(r"""For each repetition, take the median fitted log-odds coefficient in each sector
over 1,000 bootstrap fits. Subtract the median outside the planted regions to obtain $r_j$.
Let $P$ contain the 38 positive sectors and $N$ the 16 negative sectors.
\[
 S_+ = \frac{\#\{j\in P:r_j>0\}}{38}, \qquad
 S_- = \frac{\#\{j\in N:r_j<0\}}{16}.
\]
A zero earns no credit. The neutral gap contributes to leakage but falls outside both
sign counts. A reversed sign inside a planted region affects alignment but does not add
to leakage.""")
    note("The next two pages compare matched fits. Pages 4--5 show paired examples. "
         "Page 6 covers the three profiles with only positive effects.")


def paired_tables(counts):
    sheet("Perimeter and center on matched inputs")
    add("The perimeter study yielded 678 matched pairs out of 800 attempts per method. "
        "Each row holds the profile, sampling scheme and setting fixed. A setting gives "
        "tracking samples per draw / possession draws per bootstrap. IDs recur across rows.")
    for region, title in [("positive", "Positive perimeter · 38 sectors"),
                          ("negative", "Negative center · 16 sectors")]:
        sub(title)
        rows = []
        for labels, results in rows_for(counts, "perimeter", region):
            n, q, s, gap = results[0]
            rows.append(labels + [n, number(q), number(s), number(gap)])
        table(["Sampling", "Setting", "Pairs", "QUT", "Spline", "Paired change"], rows, 2, split=4)
    note("QUT and spline columns give median correct counts. Paired change gives the "
         "median of QUT minus spline counts within repetition. A half sector can result "
         "from averaging the two central counts when the sample size is even.")
    key("Under uniform sampling the spline has the higher median positive count at "
        "all four settings. Under balanced sampling QUT has the higher median at all four. "
        "Five of the eight median differences for the perimeter are zero.")
    note("These descriptive results condition on successful fits. The shared IDs across "
         "settings preclude treating the 678 pairs as independent observations.")


def sensitivity(counts):
    sheet("Sensitivity to small estimates")
    add(r"""Even a very small coefficient can have the correct sign. As an exploratory
check, let $M=\max_j |r_j|$ over the entire court for each fit. Count a positive sector
when $r_j>cM$ and a negative one when $r_j<-cM$. The cutoffs $c$ are 0, 0.01 and 0.05.
Each cell gives the median correct count for \textbf{QUT / spline} on the same pairs as page 2.""")
    for region, title in [("positive", "Positive perimeter · out of 38"),
                          ("negative", "Negative center · out of 16")]:
        sub(title)
        rows = []
        for labels, results in rows_for(counts, "perimeter", region):
            rows.append(labels + [f"{number(q)} / {number(s)}" for _, q, s, _ in results])
        table(["Sampling", "Setting", "Sign only", r"Above 1\%", r"Above 5\%"], rows, 2, split=4)
    key(r"At 50 samples and 500 draws under uniform sampling, the positive counts "
        r"change from 26 / 29 with no cutoff to 21 / 21 at 5\%. The corresponding "
        r"negative counts change from 14 / 12 to 12 / 8.")
    note("The peak can occur outside the planted regions. A large off-target estimate raises "
         "the cutoff for the entire map. The thresholds illustrate sensitivity and have no "
         "calibrated inferential meaning.")


def plates(canvas, counts, scheme):
    sheet(f"Paired examples · {scheme.lower()} sampling")
    add("Each row uses one repetition for both methods. We reuse the example ranked "
        "at the median of the two methods' mean whole-grid cosine among IDs common "
        "to both schemes. A different ID can appear at each setting.")
    with np.load(HERE / "atlas-maps.npz", allow_pickle=False) as maps:
        for t, d in SETTINGS:
            prefix = f"{t}_{d}_perimeter_{scheme}_50_"
            name, = [k for k in maps.files if k.startswith(prefix) and k.endswith("_qut")]
            i = int(name.split("_")[-2])
            choices = [(i, prefix + f"{i:03d}_{m}") for m in METHODS]
            page, rows = draw_example(canvas, counts, t, d, scheme, choices, maps)
            labels = [rf"Positive {r[2]} \quad Negative {r[3]}" for r in rows]
            add(r"\recoveryrow{tint}{%d}{%s}{QUT}{Spline}{Planted target · ID %03d}{%s}{%s}"
                % (page, setting_name(t, d), i, *labels))
    note(r"Samples / draws. Solid and dashed lines enclose positive and negative sectors. "
         r"An $\times$ marks a missed sign. Red is positive and blue negative relative to each map's peak.")


def other_profiles(counts):
    sheet("Profiles with only positive effects")
    add("The reference and side profiles contain no negative target sectors. Negative "
        "sign recovery is undefined for these profiles. The table reports median positive "
        "counts among matched completions, with no magnitude cutoff.")
    for p in ("reference", "high_y_side", "low_y_side"):
        n = counts.loc[counts.index.get_level_values("profile") == p, "positive_sectors"].iloc[0]
        sub(f"{PROFILES[p]} · {n} positive sectors")
        rows = []
        for t, d in SETTINGS:
            row = [setting_name(t, d)]
            for s in SCHEMES:
                pairs_n, q, b, _ = compare(counts, t, d, p, s, "positive")
                row.extend([pairs_n, f"{number(q)} / {number(b)}"])
            rows.append(row)
        table(["Setting", "Uniform pairs", "QUT / spline", "Balanced pairs", "QUT / spline"], rows)
    sub("Scope and reproducibility")
    add("Each repetition starts with 25 distinct source possessions. Settings give tracking "
        "samples / possession draws. The analysis covers all 2,687 matched completions "
        "across the four profiles. Counts use only sectors with a planted effect and do "
        "not penalize false signals elsewhere. Read them alongside recovery and leakage.")
    note(r"The accompanying \texttt{sign-recovery.csv} reports the counts for each fit "
         r"at all three cutoffs. The original \texttt{attempts.csv} gives fit status, "
         r"cosine and leakage. The report uses saved coefficients without refitting.")


def build(output, compile_tex):
    work = output / "tex-sign-recovery"
    work.mkdir(exist_ok=True, parents=True)
    counts = count_signs()
    csv = output / "sign-recovery.csv"
    reconstructed = counts.to_csv(lineterminator="\n")
    if reconstructed != (DATA / csv.name).read_text():
        raise ValueError("Published sign counts differ from the reconstructed table")
    csv.write_text(reconstructed, encoding="utf8", newline="\n")
    pages.clear()
    canvas = Canvas(str(work / "recovery.pdf"), pagesize=(450, 74), pageCompression=1)
    introduction(canvas, counts)
    paired_tables(counts)
    sensitivity(counts)
    for scheme in SCHEMES:
        plates(canvas, counts, scheme)
    canvas.save()
    other_profiles(counts)
    render(output, work, STEM, "Exploratory sign recovery", compile_tex)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent / "tmp" / "supplements")
    parser.add_argument("--tex-only", action="store_true")
    args = parser.parse_args()
    build(args.output.resolve(), not args.tex_only)
