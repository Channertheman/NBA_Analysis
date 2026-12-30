"""Build the single-column reports from the published recovery data."""
import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results" / "25-source-possessions"
PROFILES = dict(reference="Reference", high_y_side="High y side",
                low_y_side="Low y side", perimeter="Perimeter")
SCHEMES = ["Uniform", "Balanced"]
METHODS = {"qut": "QUT", "splines": "Spline"}
GROUPS = [(p, s) for p in PROFILES for s in SCHEMES]
SETTINGS = [(50, 500), (50, 1000), (100, 500), (100, 1000)]
# Counts of the first failure in each spline attempt, from the saved R logs.
# Nonconvergence (planted, null), step correction (planted, null), interruptions.
FAILURES = {(50, 500): (29, 30, 0, 0, 0), (50, 1000): (38, 53, 3, 0, 8),
            (100, 500): (74, 69, 0, 1, 112), (100, 1000): (87, 122, 0, 7, 0)}
POOLS = dict(reference=681, high_y_side=474, low_y_side=564, perimeter=537)
SCORE = "score"
COS = "planted_whole_grid_cosine"
LEAK = "planted_outside_energy_fraction"
TIME = "paired_seconds"
attempts = pd.read_csv(DATA / "attempts.csv", float_precision="round_trip")
attempts[SCORE] = attempts[COS].clip(lower=0) * (1 - attempts[LEAK])
attempts["baseline"] = (attempts.null_whole_grid_cosine.clip(lower=0)
                        * (1 - attempts.null_outside_energy_fraction))
groups = pd.read_csv(DATA / "group-recovery.csv").set_index(
    ["samples", "draws", "profile", "scheme", "method"])
prob = pd.read_csv(DATA / "scoring-probabilities.csv").set_index(["profile", "scheme"])
runs = pd.read_csv(DATA / "source-runs.csv")
contrasts = pd.read_csv(DATA / "sampling-contrasts.csv").set_index(
    ["samples", "draws", "profile", "method"])


def fmt(x, places=3):
    return f"{x:.{places}f}" if round(x, places) else f"{0:.{places}f}"


def pct(x):
    return f"{100*x:.1f}\\%"


def delta(x, places=3):
    return "$" + (f"{x:+.{places}f}" if round(x, places) else fmt(0, places)) + "$"


pages = []


def sheet(title):
    pages.append(r"\sheet{%02d}{%s}" % (len(pages)+1, title))


def add(text):
    pages[-1] += "\n" + text.strip() + "\n"


def sub(title):
    add(r"\sub{" + title + "}")


def note(text):
    add(r"\note{" + text + "}")


def key(text):
    add(r"\keypoint{" + text + "}")


def table(header, rows, left=1, compact=False, split=0):
    columns = "l"*left + "r"*(len(header)-left)
    lines = [r"\par\begingroup\sffamily" + (r"\footnotesize" if compact else r"\small"),
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + columns + r"@{}}\toprule",
             " & ".join(r"\textbf{" + h + "}" for h in header) + r"\\\midrule"]
    for i, row in enumerate(rows):
        if len(row) != len(header):
            raise ValueError(row)
        if i and split and i % split == 0:
            lines.append(r"\addlinespace[3pt]")
        lines.append(" & ".join(map(str, row)) + r"\\")
    lines.append(r"\bottomrule\end{tabular*}\par\endgroup")
    add("\n".join(lines))


def subset(t, d):
    return attempts[(attempts.samples == t) & (attempts.draws == d) &
                    attempts.status.eq("complete")].set_index(
                        ["profile", "scheme", "method", "simulation"]).sort_index()


def pairs(frame):
    return frame.xs("qut", level="method")[[SCORE, LEAK]].subtract(
        frame.xs("splines", level="method")[[SCORE, LEAK]]).dropna()


def common_ids(frame, p):
    return sorted(set.intersection(*(set(frame.loc[p, s, m].index)
                                     for s in SCHEMES for m in METHODS)))


QUANTILES = (5, 25, 50, 75, 95)
# The original group table includes only the middle three percentiles.
GROUP_PERCENTILES = {25: "p25", 50: "median", 75: "p75"}


def recovery_examples():
    """Nearest observed fit to each method's percentiles on matched IDs, by group."""
    rows = []
    for t, d in SETTINGS:
        f = subset(t, d)
        for p, s in GROUPS:
            ids = sorted(set(f.loc[p, s, "qut"].index) & set(f.loc[p, s, "splines"].index))
            for m in METHODS:
                fit = f.loc[p, s, m].loc[ids]
                saved = groups.loc[t, d, p, s, m]
                if len(ids) != saved.both_completed:
                    raise ValueError(f"Wrong denominator for {t}, {d}, {p}, {s}")
                for q in QUANTILES:
                    value = fit.score.quantile(q / 100, interpolation="linear")
                    if q in GROUP_PERCENTILES:
                        suffix = GROUP_PERCENTILES[q]
                        np.testing.assert_allclose(value, saved[f"moderate_score_matched_{suffix}"],
                                                   rtol=0, atol=1e-8)
                    distance = (fit.score - value).abs()
                    # Equal distances, including midpoints between two fits, favor lower ID.
                    sim = int(distance[distance <= distance.min() + 1e-12].index.min())
                    found = fit.loc[sim]
                    rows.append([t, d, p, s, m, q, len(ids), value, sim,
                                 found.score, found[COS], found[LEAK]])
    return pd.DataFrame(rows, columns=[
        "samples", "draws", "profile", "scheme", "method", "percentile",
        "matched_pairs", "quantile_score", "simulation", "fit_score", "cosine", "leakage",
    ])


def map_key(r):
    return f"{r.samples}_{r.draws}_{r.profile}_{r.scheme}_{r.simulation:03d}_{r.method}"


def checked_map(raw, target, cosine, leakage):
    if raw.shape != (20, 10) or not np.isfinite(raw).all():
        raise ValueError("Expected finite 20 by 10 median coefficients")
    outside = target == 0
    centered = raw - np.median(raw[outside])
    energy = np.sum(centered**2)
    c = np.sum(centered * target) / (np.sqrt(energy) * np.linalg.norm(target)) if energy else 0
    leak = np.sum(centered[outside]**2) / energy if energy else 0
    np.testing.assert_allclose([c, leak], [cosine, leakage], rtol=1e-8, atol=1e-10)
    return centered


def summary_differences(diff):
    wins = (diff.score > 1e-12).sum()
    losses = (diff.score < -1e-12).sum()
    ties = len(diff) - wins - losses
    return (f"Among {len(diff):,} matched pairs, QUT scored higher in {wins:,}, "
            f"splines scored higher in {losses:,} and {ties} tied. "
            r"A tie means the absolute score difference was at most $10^{-12}$. "
            f"QUT had lower leakage in {(diff[LEAK] < 0).sum():,} pairs.")


def model():
    sub("Generating a binary outcome")
    add(r"""For possession $i$, let $V_i$ contain its distinct visited sectors. Each positive
sector adds $0.04$ and each negative perimeter sector subtracts $0.05$. With planted
sector effect $a_j$, the probability of scoring is
\[
  p_i = \min\!\left(1,\max\!\left(0,\;0.30+\sum_{j\in V_i} a_j\right)\right).
\]
The null condition uses $p_i=0.30$ throughout. The two conditions share a uniform
random draw for each possession. These binary outcomes remain fixed during resampling.""")
    sub("Fitting the spatial pattern")
    add(r"""Each design row indicates which sectors appear among the sampled positions.
The first model uses logistic regression with a total variation penalty. The quantile
universal threshold (QUT) sets the penalty on the first bootstrap of each condition.
The second model uses a thin-plate spline basis with 20 functions, no separate
intercept and GCV.Cp smoothing in R's \texttt{mgcv} package.""")


def probability_table():
    table(["Profile", "Uniform", "Balanced", "At 1, uniform", "At 1, balanced"], [
        [label] + [pct(prob.loc[(p, s), col]) for col in ("mean_probability", "saturated_fraction")
                   for s in SCHEMES] for p, label in PROFILES.items()])
    note("Uniform and Balanced give the mean planted probabilities. The last two columns give "
         "the share of probabilities equal to one. Each group includes all 100 repetitions, "
         "including those with subsequent fit failures.")


def sources(settings):
    sheet("Data and reproducibility")
    sub("Source possessions")
    add(r"""The sustained-crossing sensitivity cohort contains 315,756 tracking rows for 820 Toronto
possessions across ten games. The primary observational cohort contains 882 possessions.
For this experiment the crossing rule excludes possessions with at least two stable side
changes, using a two-foot dead band and a half-second dwell time.""")
    sub("Simulation plan")
    table(["Samples", "Draws", "Reference", "High y", "Low y", "Perimeter"],
          [[t, f"{d:,}"] + [runs[(runs.samples == t) & (runs.draws == d) &
           (runs.profile == p)].plan_rows.iloc[0].replace(" ", "--") for p in PROFILES]
           for t, d in settings])
    note(r"One-based data rows in \texttt{Simulation\_construction\_plan.csv}. "
         "Each row pair lists QUT first and splines second. Both sampling schemes use those rows.")
    sub("Checking the numbers")
    add(r"""The file \texttt{attempts.csv} records the status, elapsed time and recovery components
of each scheduled method attempt. The group summaries are in \texttt{group-recovery.csv}.
Use \texttt{source-runs.csv} to match each profile and scheme to its checkpoint batch.
Resumed runs contribute once per repetition.

Run \texttt{python scripts/verify\_results.py} from the repository root to check the
cohort totals, simulation plan, paired scores and threshold counts. The report builder
uses the stored median maps and score components. It does not refit the models.""")
    sub("Implementation")
    add(r"""\href{https://github.com/Channertheman/NBA_Analysis/tree/codex/publication-guide}{Project repository}.
The simulation notebook defines the targets. Python and R scripts implement the
bootstrap and both estimators. The reproduction guide includes a matched example
and lists the required software.""")
    sub("Methodological references")
    add(r"""{\small\raggedright
Giacobino, C., Sardy, S., Diaz-Rodriguez, J., \& Hengartner, N. (2017).
Quantile universal threshold. \emph{Electronic Journal of Statistics, 11}(2), 4701--4722.\\
\href{https://doi.org/10.1214/17-EJS1366}{doi:10.1214/17-EJS1366}\quad
\href{https://arxiv.org/abs/1511.05433}{Free preprint}

Diaz-Rodriguez, J., Gomez, J. P., Orange, J. P., Burkett-Cadena, N. D., Wisely, S. M.,
Blackburn, J. K., \& Sardy, S. (2025). Tomographic reconstruction of disease transmission
landscapes from GPS-recorded random paths. \emph{The Annals of Applied Statistics, 19}(4), 3244--3260.\\
\href{https://doi.org/10.1214/25-AOAS2091}{doi:10.1214/25-AOAS2091}\quad
\href{https://arxiv.org/abs/2404.04455}{Free preprint}\par}""")
    note(r"Input file SHA-256, as recorded at simulation time\\"
         r"{\footnotesize\ttfamily eeb869560026b3c6d464573bbbe7e76e5bfab4bc7a18594819bd5a1ae48d03cf}")


def draw_map(canvas, x, values, target, *, mark_errors=False):
    # Each court is 20 columns wide and 10 rows high. Preserve the original orientation.
    step = 7.2
    values = values / (np.abs(values).max() or 1)
    for i, j in np.ndindex(values.shape):
        v = values[i, j]
        end = np.array([162, 24, 55] if v >= 0 else [24, 76, 134])
        rgb = (np.array([250, 250, 248])*(1-abs(v)) + end*abs(v))/255
        canvas.setFillColorRGB(*rgb)
        canvas.rect(x+i*step, j*step+1, step+.06, step+.06, stroke=0, fill=1)
    canvas.setStrokeColorRGB(.45, .5, .53)
    canvas.setLineWidth(.45)
    canvas.rect(x, 1, 144, 72)
    # Outlines are fixed by the planted signs, independent of the fitted colors.
    canvas.saveState()
    for region, negative in ((target > 0, False), (target < 0, True)):
        if not region.any():
            continue
        edges = canvas.beginPath()
        for i, j in np.argwhere(region):
            for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
                if 0 <= i+dx < 20 and 0 <= j+dy < 10 and region[i+dx, j+dy]:
                    continue
                xx = x + step*(i + (dx > 0))
                yy = 1 + step*(j + (dy > 0))
                edges.moveTo(xx, yy)
                edges.lineTo(xx+step*abs(dy), yy+step*abs(dx))
        if negative:
            # A continuous light underlay keeps the dashes visible on dark fills.
            canvas.setStrokeColorRGB(1, 1, 1)
            canvas.setLineWidth(1.7)
            canvas.drawPath(edges)
            canvas.setDash(2.3, 1.3)
        canvas.setStrokeColorRGB(.03, .06, .1)
        canvas.setLineWidth(.95)
        canvas.drawPath(edges)
    canvas.restoreState()
    if mark_errors:
        canvas.saveState()
        for i, j in np.argwhere((target != 0) & (values * target <= 0)):
            cx, cy = x + step*(i+.5), 1 + step*(j+.5)
            for color, width in [(1, 1.7), (0, .85)]:
                canvas.setStrokeGray(color)
                canvas.setLineWidth(width)
                canvas.line(cx-1.7, cy-1.7, cx+1.7, cy+1.7)
                canvas.line(cx-1.7, cy+1.7, cx+1.7, cy-1.7)
        canvas.restoreState()


def boundary_key(profile):
    if profile == "perimeter":
        return r"Solid ($+$), dashed ($-$)."
    return "Solid lines mark the target."


def atlas(t, d, frame, ids, work):
    canvas = Canvas(str(work/"maps.pdf"), pagesize=(450, 74), pageCompression=1)
    page = 0
    with np.load(HERE / "atlas-maps.npz", allow_pickle=False) as maps:
        for p, s in GROUPS:
            target = maps[p]
            sheet(f"Paired fits · {PROFILES[p]}, {s.lower()}")
            add(f"Ranked by mean whole-grid cosine across methods among {len(ids[p])} common IDs. "
                r"Each row shows one repetition. $C$ is cosine, $R$ is recovery and $L$ is leakage.")
            add(r"{\sffamily\small\bfseries\triplet{Planted pattern}{QUT estimate}{Spline estimate}}")
            for rank in (5, 25, 50, 75, 95):
                page += 1
                prefix = f"{t}_{d}_{p}_{s}_{rank}_"
                name, = [n for n in maps.files if n.startswith(prefix) and n.endswith("_qut")]
                sim = name.split("_")[-2]
                if int(sim) not in ids[p]:
                    raise ValueError(name)
                draw_map(canvas, 1, target, target)
                labels = []
                for x, m in zip([153, 305], METHODS):
                    raw = maps[prefix+sim+"_"+m]
                    row = frame.loc[(p, s, m, int(sim))]
                    c, leak = row[COS], row[LEAK]
                    r = checked_map(raw, target, c, leak)
                    draw_map(canvas, x, r, target)
                    labels.append(f"$C{{=}}{fmt(c)}\\; R{{=}}{fmt(row.score)}\\; L{{=}}{pct(leak)}$")
                canvas.showPage()
                add(r"\atlasrow{%d}{%d}{%s}{%s}{%s}" % (page, rank, sim, *labels))
            note(r"\textcolor[HTML]{184C86}{\textbf{Blue} $-1$} \quad White $0$ \quad "
                 r"\textcolor[HTML]{A21837}{\textbf{Red} $+1$} \quad "
                 + boundary_key(p) + " Colors use each map's own peak. Scores use unscaled maps.")
    canvas.save()


def prepare_quantile_maps():
    """Join the published percentile index to original bootstrap medians."""
    catalog = recovery_examples()
    pd.testing.assert_frame_equal(catalog, pd.read_csv(DATA / "recovery-quantiles.csv"),
                                  rtol=1e-10, atol=1e-12)
    figures = {}
    with (np.load(HERE / "recovery-quantiles.npz", allow_pickle=False) as estimates,
          np.load(HERE / "atlas-maps.npz", allow_pickle=False) as targets):
        if set(estimates.files) != {map_key(r) for r in catalog.itertuples()}:
            raise ValueError("Quantile map keys disagree with selected repetitions")
        for row in catalog.itertuples():
            target = targets[row.profile]
            recovered = checked_map(estimates[map_key(row)], target, row.cosine, row.leakage)
            index = row.samples, row.draws, row.profile, row.scheme, row.percentile
            figures.setdefault(index, {})[row.method] = (row, recovered)
    return figures


def score_figures(work, settings, examples):
    """Draw each three-panel row once. Reuse it on the opening page."""
    canvas = Canvas(str(work / "recovery.pdf"), pagesize=(450, 74), pageCompression=1)
    figures = {}
    with np.load(HERE / "atlas-maps.npz", allow_pickle=False) as targets:
        for p, s in GROUPS:
            target = targets[p]
            for t, d in settings:
                for q in ([50] if len(settings) > 1 else QUANTILES):
                    index = t, d, p, s, q
                    pair = examples[index]
                    draw_map(canvas, 1, target, target)
                    for x, method in zip((153, 305), METHODS):
                        draw_map(canvas, x, pair[method][1], target)
                    figures[index] = (canvas.getPageNumber(), *(pair[m][0] for m in METHODS))
                    canvas.showPage()
    canvas.save()
    return figures


def map_score(value):
    # Several positive lower-tail scores vanish at the usual three decimals.
    return fmt(value, 6 if 0 < value < .001 else 3)


def recovery_row(figure, heading, compact=False, limits=None):
    page, a, b = figure
    band = "tint" if a.percentile == 50 else "mist"
    header = [heading]
    for r in (a, b):
        title = f"{METHODS[r.method]} " + map_score(r.quantile_score)
        if limits:
            lo, hi = (map_score(tail[r.method][0].quantile_score) for tail in limits)
            title += rf" \normalfont\sffamily\footnotesize [{lo}, {hi}]"
        header.append(title)
    detail = ["Planted target"] + [
        rf"ID {r.simulation:03d} \enspace $R={map_score(r.fit_score)}$"
        + ("" if compact else rf" \enspace $L={pct(r.leakage)}$") for r in (a, b)]
    add(r"\recoveryrow{%s}{%d}{%s}{%s}{%s}{%s}{%s}{%s}" % (band, page, *header, *detail))


def opening_map(figures, t, d, comparison=False):
    figure = figures[t, d, "reference", "Balanced", 50]
    recovery_row(figure, "Median recovery", compact=True)
    label = f"{t} samples, {d:,} draws, " if comparison else ""
    note(f"Reference profile, balanced sampling, {label}{figure[1].matched_pairs} matched pairs. "
         "Headings show median scores. Each ID marks the nearest fit, with its score $R$. "
         "Red and blue show positive and "
         "negative effects on separate peak scales. Black outlines mark the target.")


def quantile_atlas(figures, setting=None, examples=None):
    for p, s in GROUPS:
        label = PROFILES[p]
        if setting:
            t, d = setting
            n = figures[t, d, p, s, 50][1].matched_pairs
            sheet(f"Recovery percentiles · {label}, {s.lower()}")
            add(f"Headings show each method's score percentiles across {n} matched repetitions. "
                r"Below each map, $R$ and $L$ give recovery and leakage for the nearest fit. IDs can differ.")
            add(r"\begingroup\renewcommand{\panelpad}{1pt}")
            for q in QUANTILES:
                heading = "Median (50th)" if q == 50 else f"{q}th percentile"
                recovery_row(figures[t, d, p, s, q], heading)
            add(r"\endgroup")
        else:
            sheet(f"Median recovery · {label}, {s.lower()}")
            add("Each row gives tracking samples / possession draws and the median recovery "
                "for each method among paired successes. The fit nearest each median appears below. "
                "Brackets give the 5th and 95th percentiles. The two IDs can differ.")
            for t, d in SETTINGS:
                row = figures[t, d, p, s, 50]
                limits = [examples[t, d, p, s, q] for q in (5, 95)]
                recovery_row(row, rf"{setting_name(t,d)} \enspace {row[1].matched_pairs} pairs",
                             limits=limits)
            note(r"Under each fit, $R$ is its observed recovery score and $L$ is its leakage. "
                 "An interpolated median can differ from the closest observed score.")
        note(r"\textcolor[HTML]{184C86}{\textbf{Blue} $-1$} \quad White $0$ \quad "
             r"\textcolor[HTML]{A21837}{\textbf{Red} $+1$} \quad "
             "Each map uses its own peak. " + boundary_key(p))


def setting_report(t, d, work, examples):
    figures = score_figures(work, [(t, d)], examples)
    f = subset(t, d)
    ids = {p: common_ids(f, p) for p in PROFILES}
    diff = pairs(f)
    common = {(p, s, m): f.loc[p, s, m].loc[ids[p]].median(numeric_only=True)
              for p, s in GROUPS for m in METHODS}
    g = groups.loc[(t, d)]
    if not all(common[p, s, "qut"].score > common[p, s, "splines"].score for p, s in GROUPS):
        raise ValueError("Review the paired conclusion")
    sheet("Spatial recovery from 25 possessions")
    add(rf"{{\large\sffamily {t} tracking samples per draw $\cdot$ {d:,} possession draws per bootstrap}}")
    add("We used real trajectories from ten Toronto Raptors games and simulated scoring "
        "outcomes from four planted patterns. Each repetition used 25 distinct possessions.")
    opening_map(figures, t, d)
    key(r"\textbf{Recovery.} Total variation logistic regression tuned by the quantile universal "
        "threshold (QUT) had a higher median recovery score than thin-plate splines in all eight "
        "profile and sampling comparisons on common successful repetitions.")
    sub("Completion by profile")
    add(f"Both estimators completed {len(diff)} of 800 paired attempts. QUT completed all 800. "
        f"Splines failed in {800-len(diff)}. Each attempt covers the planted and constant-probability conditions.")
    table(["Profile", "QUT U", "Spline U", "QUT B", "Spline B", "Common IDs"],
          [[label, *[len(f.loc[p, s, m]) for s in SCHEMES for m in METHODS], len(ids[p])]
           for p, label in PROFILES.items()])
    note("U denotes uniform sampling and B denotes balanced sampling. Each method and "
         "sampling column counts completions out of 100. Common IDs completed under both "
         "methods and both sampling schemes within the profile.")
    sub("Limits of the comparison")
    add("Failed fits leave the matched analysis. The results describe recovery conditional "
        "on success. The threshold was exceeded in all 800 planted and all 800 null runs, "
        "so exceedance did not distinguish the two conditions.")
    sub("Guide to the supplement")
    add("Design and scores, pp. 2--5. Score percentiles, pp. 6--13. Paired maps, "
        "pp. 14--21. Diagnostics and reproducibility, pp. 22--26.")
    sheet("Simulation design")
    sub("Sampling from observed trajectories")
    add(r"""The source pool contains 820 possessions in ten games. Uniform sampling selects 25
distinct possessions without replacement. Balanced sampling classifies a possession as
high exposure if at least 20\% of its recorded frames fall in positive-effect sectors.
Odd repetition IDs draw 13 high and 12 low exposures. Even IDs reverse the split.""")
    table(["Planted profile", "High exposure", "Low exposure", "High share"],
          [[PROFILES[p], n, 820-n, pct(n/820)] for p, n in POOLS.items()])
    note("The stratification uses the known target. The high-exposure group can therefore "
         "change with the planted profile. Balance applies only to the initial sample.")
    model()
    sub("Resampling within a repetition")
    add(f"Each of the 1,000 bootstrap replicates draws {d:,} possessions from the 25 and "
        f"samples {t} tracking positions within each draw, with replacement at both levels. "
        "Both methods use the same inputs within a scheme. The experiment repeats 100 times "
        "for each profile and scheme.")
    sheet("How to read the recovery scores")
    targets(work)
    add(r"\input{metrics.tex}")
    sheet("Recovery on common repetitions")
    add("Within each profile the same IDs contribute to all four rows. The table reports "
        "medians of whole-grid cosine, primary recovery score and leakage. "
        "Higher cosine and recovery are better. Lower leakage is better.")
    table(["Profile", "Sampling", "Method", "IDs", "Cosine", "Recovery", "Leakage"],
          [[PROFILES[p], s, METHODS[m], len(ids[p]), fmt(row[COS]), fmt(row.score), pct(row[LEAK])]
           for (p, s, m), row in common.items()], 3, split=4)
    sub("Within each sampling scheme")
    add(summary_differences(diff))
    note("This count uses every ID where both estimators succeeded within the same scheme. "
         "The table also requires success in the other scheme. This explains the different denominators.")
    key("The median within-pair QUT advantage was " + fmt(diff.score.median()) +
        ". Median leakage was " + fmt(-100*diff[LEAK].median(), 1) +
        " percentage points lower in paired differences. The difference of two medians can give a different result.")
    sheet("How balanced sampling changes recovery")
    sub("Scoring probabilities")
    probability_table()
    sub("Differences between the two group medians")
    rows = []
    for p in PROFILES:
        for m in METHODS:
            r = common[p, "Balanced", m] - common[p, "Uniform", m]
            rows.append([PROFILES[p], METHODS[m], len(ids[p]), delta(r[COS]),
                         delta(r.score), delta(100*r[LEAK], 1)])
    table(["Profile", "Method", "IDs", "Cosine", "Recovery", "Leakage (pp)"], rows, 2, split=2)
    note("Each entry subtracts the uniform median from the balanced median on the common "
         "IDs, before rounding. Leakage is measured in percentage points (pp). "
         "A positive recovery change or negative leakage change favors balanced sampling.")
    sub("Two ways to compare the maps")
    add("Pages 6--13 show the 5th, 25th, 50th, 75th and 95th percentiles of each "
        "method's recovery scores across repetitions where both methods succeeded within "
        "a scheme. Each map uses the median in each sector over 1,000 bootstrap fits.")
    add("Interpolation can put a percentile between two scores. We show the nearest fit, "
        "breaking ties by the lowest repetition ID. A score of zero can occur when the "
        "estimated map has negative cosine with the target. The percentiles describe "
        "variation across repetitions.")
    add("Pages 14--21 compare the same repetition for both methods. They rank IDs "
        "common to both schemes by the mean of the two whole-grid cosines.")
    quantile_atlas(figures, (t, d))
    atlas(t, d, f, ids, work)
    sheet("Calibration under a constant probability")
    add(r"""Under the simulation null each source possession scores with probability $0.30$.
Under each condition, the first bootstrap supplies the design for 1,000 calibration draws.
The penalty is the 95th percentile of their statistics.
\[
 \lambda_{\mathrm{QUT}}=Q_{0.95}\bigl(\lambda_{\max}^{(1)},\ldots,\lambda_{\max}^{(1000)}\bigr).
\]
We count an exceedance when $\lambda_{\max}^{\mathrm{obs}}>\lambda_{\mathrm{QUT}}$.""")
    q = g.xs("qut", level="method")
    for col in ["threshold_exceeds_planted", "threshold_exceeds_null"]:
        if not q[col].eq(100).all():
            raise ValueError("Check calibration counts")
    key(r"\textbf{800 of 800 in both conditions.} Every group had 100 exceedances out of "
        "100 attempts under both planted and null outcomes. The threshold cannot identify "
        "the presence of the planted signal in this experiment.")
    sub("Spatial variation of the fitted maps")
    add(r"""Total variation (TV) sums absolute log-odds differences over neighboring sectors
in the uncentered median map $m$. Each horizontal or vertical edge in $E$ counts once.
\[
 \operatorname{TV}(m)=\sum_{(j,k)\in E}|m_j-m_k|.
\]""")
    table(["Profile", "Sampling", "QUT planted", "QUT null", "Spline planted", "Spline null"],
          [[PROFILES[p], s] + [fmt(g.loc[(p,s,m), col],2) for m in METHODS
           for col in ["tv_median","tv_null_median"]] for p,s in GROUPS],2)
    note("Entries are medians over each method's completed repetitions. A map can vary "
         "substantially while having little alignment with the planted target.")
    add("Calibration generates fresh outcomes on the resampled design. The experiment "
        "repeatedly draws the same 25 labeled possessions. These two null distributions "
        "differ, which limits interpretation of the nominal threshold.")
    sheet("Runtime and incomplete fits")
    add("Times are medians in seconds for one successful method attempt. Each includes "
        "preparation, both conditions and export. QUT also performs 1,000 calibration draws per condition.")
    table(["Profile","Sampling","QUT (s)","Spline (s)","QUT failed","Spline failed"],
          [[PROFILES[p],s,*[fmt(f.loc[p,s,m][TIME].median(),1) for m in METHODS],
            *[100-len(f.loc[p,s,m]) for m in METHODS]] for p,s in GROUPS],2)
    sub("First recorded cause of failure")
    a,b,c,e,interrupt = FAILURES[t,d]
    if a+b+c+e != 800-len(diff):
        raise ValueError("Check failure totals")
    table(["Spline fitting issue","Planted","Null","Total"],
          [["Did not converge",a,b,a+b],["Step size correction",c,e,c+e],
           ["All failures",a+c,b+e,a+b+c+e]])
    add("An attempt failed if either condition could not be fit. The table counts only the "
        "first such failure per attempt. Successful-fit summaries exclude failures.")
    if interrupt:
        note(f"Separate from fit failures, the logs record {interrupt} interrupted worker exits "
             "during shutdowns. Resumed repetitions contribute once to the final results.")
    sub("Timing context")
    add(("Four workers ran the reference profile. Six workers ran the other profiles with "
         "an optimized preparation step. " if (t,d)==(50,500) else "The batch used six concurrent workers. ")
        + "Machine load and concurrency affect elapsed time. These figures describe the "
        "observed workflow and exclude paused time.")
    sub("Scope of inference")
    add("The fitted models use log odds, while the generator adds effects on the probability "
        "scale. Results are specific to these four targets, the source pool and the chosen "
        "spline basis. Reusing source trajectories limits generalization to other games.")
    if (t,d)==(50,1000):
        sheet("Increasing draws from 500 to 1,000")
        old = subset(50,500)
        add("Each row matches successful attempts across both draw counts for the same profile, "
            "scheme, method and repetition ID. The inputs share trajectories and outcomes. "
            "Bootstrap seeds vary with the number of draws.")
        rows = []
        for p,s in GROUPS:
            for m in METHODS:
                fields = [COS,SCORE,LEAK,TIME]
                changes = (f.loc[p,s,m][fields] - old.loc[p,s,m][fields]).dropna()
                r = changes.median()
                rows.append([PROFILES[p],s,METHODS[m],len(changes),delta(r[COS]),delta(r.score),
                             delta(100*r[LEAK],1),delta(r[TIME],1)])
        table(["Profile","Sampling","Method","IDs","Cosine","Recovery","Leakage (pp)","Time (s)"],
              rows,3,True,4)
        note("Values are median within-ID changes, calculated as 1,000 draws minus 500. "
             "The cross-setting report requires success at all four settings, a stricter rule.")
        sub("What changes with more draws?")
        add("Larger bootstraps reuse the same 25 original labels more often. They increase "
            "the number of design rows without increasing the number of original outcomes. "
            "The reference profile also changed from four to six workers between these batches.")
    else:
        sheet("Planted and null recovery on common IDs")
        add("Both columns compare the fitted map with the same planted pattern. The null "
            "column measures how closely fits from constant-probability outcomes happen "
            "to resemble that pattern.")
        table(["Profile","Sampling","Method","IDs","Planted score","Null score"],
              [[PROFILES[p],s,METHODS[m],len(ids[p]),fmt(r.score),fmt(r.baseline)]
               for (p,s,m),r in common.items()],3,split=4)
        sub("A low null score and a high exceedance rate can coexist")
        add("The recovery score measures alignment with one specific target. The threshold "
            "statistic measures whether a fitted spatial effect exceeds its calibration level. "
            "A fitted map can cross that level while resembling the target very little.")
        note("The medians here use the same successful repetitions across both methods and "
             "schemes. The following table includes all successful fits for each method.")
    sheet("Recovery among all successful fits")
    add("Each row includes every successful fit in the group. The resulting sample sizes can "
        "differ by method. Support denotes the cosine restricted to the planted region.")
    table(["Profile","Sampling","Method","N","Cosine","Support","Light","Primary","Leakage"],
          [[PROFILES[p],s,METHODS[m],int(r.completed),fmt(r.whole_grid_cosine_median),
            fmt(r.support_cosine_median),fmt(r.light_score_median),fmt(r.moderate_score_median),
            pct(r.outside_energy_fraction_median)]
           for p,s in GROUPS for m in METHODS for r in [g.loc[p,s,m]]],3,True,4)
    sub("Spread under balanced sampling")
    rows = []
    for p in PROFILES:
        row = [PROFILES[p]]
        for m in METHODS:
            lo,med,hi = f.loc[p,"Balanced",m].score.quantile([.25,.5,.75])
            row.append(f"{med:.3f}  [{lo:.3f}, {hi:.3f}]")
        rows.append(row)
    table(["Profile","QUT median [Q1, Q3]","Spline median [Q1, Q3]"],rows)
    note("The quartiles enclose the middle half of the primary scores across successful "
         "repetitions. They describe variation across repetitions, not uncertainty in a fitted coefficient.")
    sources([(t,d)])



def targets(work):
    canvas = Canvas(str(work/"targets.pdf"), pagesize=(602, 74), pageCompression=1)
    with np.load(HERE / "atlas-maps.npz", allow_pickle=False) as maps:
        for i, p in enumerate(PROFILES):
            target = maps[p]
            draw_map(canvas, 1+152*i, target, target)
    canvas.showPage()
    canvas.save()
    add(r"""\medskip
\includegraphics[width=\linewidth]{targets.pdf}\par\vspace{-5pt}
{\small\sffamily\makebox[.24\linewidth]{Reference}\hfill\makebox[.24\linewidth]{High y side}\hfill\makebox[.24\linewidth]{Low y side}\hfill\makebox[.24\linewidth]{Perimeter}\par}""")
    note(r"Planted effects per distinct visited sector. Red adds 0.04 to the scoring probability, "
         r"blue subtracts 0.05 and white leaves it unchanged. Solid and dashed lines enclose positive and negative effects, respectively. High $y$ is at the top.")


def setting_name(t, d):
    return f"{t} / {d:,}"


def comparison(work, examples):
    figures = score_figures(work, SETTINGS, examples)
    sheet("Comparing four resampling settings")
    add(r"{\large\sffamily Spatial recovery from 25 Toronto Raptors possessions per repetition}")
    add("How does resampling affect the recovery of a known spatial scoring pattern? "
        "We compared total variation logistic regression tuned by the quantile universal "
        "threshold (QUT) with thin-plate splines. Both methods used the same bootstrap inputs.")
    key(r"\textbf{Recovery.} The median paired advantage for QUT ranged from 0.137 to 0.315 "
        "across the 32 combinations of profile, sampling scheme and setting. "
        "Among the 2,687 pairs in which both methods succeeded, the median advantage was 0.208.")
    opening_map(figures, 100, 1000, comparison=True)
    sub("Completion by setting")
    rows = []
    for t,d in SETTINGS:
        f = subset(t,d)
        n = len(pairs(f))
        rows.append([t, f"{d:,}", "800 / 800", f"{n} / 800", pct(n/800), 800-n])
    table(["Samples", "Draws", "QUT", "Splines", "Spline rate", "Failures"], rows)
    note("Samples count tracking positions per drawn possession. Draws count possessions "
         "per bootstrap. Each condition uses 1,000 bootstrap replicates at every setting.")
    add("All 513 failures occurred in spline attempts. In 502 the fitter did not converge. "
        "The other 11 encountered a step size correction error. Method comparisons therefore "
        "describe repetitions where both fits succeeded.")
    sub("Recovery and detection answer different questions")
    add("The QUT statistic exceeded the threshold in all 3,200 planted and all 3,200 "
        "constant-probability runs. These results show how closely each fitted map resembles "
        "a known target. Exceedance alone failed to distinguish signal from the null.")
    note("Pages 6--9 compare profiles numerically. Pages 10--17 show median recovery maps "
         "for every profile, sampling scheme and setting.")
    sheet("Design and matching rules")
    add("Each repetition draws 25 distinct possessions from 820 eligible possessions in "
        "ten games. We study four profiles, two sampling schemes and four settings. "
        "Each group has 100 repetitions. Both methods fit both outcome conditions.")
    model()
    sub("Resampling and pairing")
    add("Within each bootstrap, we draw possessions with replacement and then sample tracking "
        "positions with replacement inside each draw. Repetition IDs link the same source "
        "possessions and outcomes across settings. The bootstrap streams vary with the setting.")
    table(["Comparison","Which repetitions enter?","Denominator"],
          [["Methods","Both estimators succeed in one group","2,687 pairs"],
           ["Settings","One estimator succeeds at all four settings","800 QUT, 402 spline"],
           ["Sampling","Both estimators succeed under both schemes","Varies by profile"]],3,True)
    note("The sampling comparison also holds the setting fixed. The same ID can use "
         "different trajectories under uniform and balanced sampling. The pooled method "
         "count includes repeated use of the same IDs across settings.")
    key("The median of paired changes summarizes a typical within-ID difference. Subtracting "
        "the two group medians instead summarizes a shift between distributions. These can differ.")
    sheet("How to read the recovery scores")
    targets(work)
    add(r"\input{metrics.tex}")
    sheet("Recovery and runtime across settings")
    add("Increasing possession draws from 500 to 1,000 lowered the median paired QUT score "
        "by 0.026 at 50 tracking samples and 0.023 at 100. Doubling tracking samples changed "
        "the median paired score by less than 0.001 at either draw count.")
    budgets = pd.read_csv(DATA / "budget-contrasts.csv").query("profile=='All' and scheme=='All'")
    for m, label in METHODS.items():
        rows = []
        b = budgets[budgets.method == m]
        sub(f"{label} changes across {b.n.iloc[0]} common repetitions")
        for r in b.itertuples():
            rows.append([setting_name(r.from_samples,r.from_draws),
                         setting_name(r.to_samples,r.to_draws),
                         delta(r.moderate_score_median_delta),delta(r.whole_grid_cosine_median_delta),
                         delta(100*r.outside_energy_fraction_median_delta,1),delta(r.paired_seconds_median_delta,0)])
        table(["From","To","Recovery","Cosine","Leakage (pp)","Time (s)"],rows,2)
    note("Settings show tracking samples / possession draws. Values are medians of paired "
         "changes from the first setting to the second. Positive leakage changes indicate "
         "more energy outside the target. Time covers both conditions for one method.")
    add(r"For QUT, pooled median recovery scores were 0.301 at 50 / 500, 0.256 at 50 / 1,000, "
        "0.302 at 100 / 500 and 0.256 at 100 / 1,000. Each value uses all 800 QUT attempts.")
    sub("Time and completion")
    add("For QUT the median time rose from 151 to 295 seconds between the smallest and "
        "largest settings. Median leakage rose from 39.3\\% to 44.7\\%. Among the 402 common "
        "spline successes the median time rose from 123 to 222 seconds. Spline completion "
        "across all attempts fell by 19.6 percentage points. Worker concurrency varied by batch.")
    sheet("Estimator differences and sampling")
    add(summary_differences(pairs(attempts.set_index(
        ["samples","draws","profile","scheme","method","simulation"]))))
    add("The median paired difference in leakage was 35.6 percentage points in QUT's favor. "
        "In every group, the paired medians favored QUT for both recovery and leakage.")
    sub("Balanced sampling lowers mean scoring probability")
    add(r"Uniform sampling draws from the whole pool. Balanced sampling splits the pool at "
        r"20\% of recorded frames in positive sectors. The two strata contribute 13 and 12 "
        "possessions, switching the larger allocation on alternating IDs.")
    probability_table()
    add("The perimeter pattern had the lowest mean probability. Its median paired QUT recovery "
        "gain under balanced sampling ranged from 0.036 to 0.051 at the three smaller settings. "
        "At 100 samples and 1,000 draws the score fell by 0.018.")
    sub("Why a threshold exceedance needs separate interpretation")
    add(r"""Each group had 100 exceedances in 100 QUT attempts for each condition. On the first
bootstrap, QUT calibrates the penalty using 1,000 fresh null response vectors from the
fitted constant-sector model. We count an exceedance when
\[
  \lambda_{\max}^{\mathrm{obs}} >
  \lambda_{\mathrm{QUT}}=Q_{0.95}\bigl(\lambda_{\max}^{(1)},\ldots,\lambda_{\max}^{(1000)}\bigr).
\]
The simulation null instead repeatedly samples 25 possessions with fixed labels.
A map can exceed this threshold while aligning poorly with the planted pattern.""")
    note("The median null recovery score was at most 0.001 for both methods at all four settings.")
    for p, label in PROFILES.items():
        sheet(f"{label} profile across settings")
        add("Within each row both estimators succeeded on the same repetition IDs. "
            "The columns report the median recovery score and median leakage for each method. "
            "Higher recovery and lower leakage indicate closer agreement.")
        for s in SCHEMES:
            sub(f"{s} sampling")
            rows = []
            for t,d in SETTINGS:
                a,b = [groups.loc[t,d,p,s,m] for m in METHODS]
                rows.append([setting_name(t,d), int(a.both_completed),
                             fmt(a.moderate_score_matched_median), fmt(b.moderate_score_matched_median),
                             pct(a.outside_energy_fraction_matched_median),
                             pct(b.outside_energy_fraction_matched_median)])
            table(["Samples / draws","Pairs","QUT score","Spline score","QUT leakage","Spline leakage"],rows)
        sub("Paired change from uniform to balanced sampling")
        rows = []
        for t,d in SETTINGS:
            a,b = [contrasts.loc[t,d,p,m] for m in METHODS]
            rows.append([setting_name(t,d),int(a.n),delta(a.moderate_score_median_delta),
                         delta(b.moderate_score_median_delta),
                         delta(100*a.outside_energy_fraction_median_delta,1),
                         delta(100*b.outside_energy_fraction_median_delta,1)])
        table(["Samples / draws","IDs","QUT score","Spline score","QUT (pp)","Spline (pp)"],rows)
        note("The last two columns give leakage changes in percentage points. Each change is "
             "the median of balanced minus uniform values for IDs with all four fits. The "
             "individual setting reports also show differences between group medians.")
    quantile_atlas(figures, examples=examples)
    sources(SETTINGS)


def build(output, compile_tex):
    output.mkdir(parents=True, exist_ok=True)
    examples = prepare_quantile_maps()
    for t,d in SETTINGS + [(0,0)]:
        work = output / f"tex-{t}-{d}"
        work.mkdir(exist_ok=True)
        pages.clear()
        if t:
            stem = f"Tracking_{t}_Bootstrap_{d}_simulation_results"
            setting = f"{t} samples / {d:,} draws"
            setting_report(t, d, work, examples)
        else:
            stem = "25_source_possession_simulation_comparison"
            setting = "Four resampling settings"
            comparison(work, examples)
        render(output, work, stem, setting, compile_tex)


def render(output, work, stem, setting, compile_tex):
    for source in ["supplement.tex", "metrics.tex"]:
        shutil.copyfile(HERE / source, work / source)
    main = (r"\def\setting{" + setting + "}\n" + r"\def\reporttitle{Spatial recovery / "
            + setting + "}\n" + r"\input{supplement.tex}")
    (work/"main.tex").write_text(main, encoding="utf8")
    (work/"body.tex").write_text("\n".join(pages), encoding="utf8")
    print(stem, len(pages), "pages", flush=True)
    if compile_tex:
        subprocess.run(["tectonic", "--keep-logs", "main.tex"], cwd=work, check=True)
        log = (work/"main.log").read_text(encoding="utf8", errors="replace")
        if any(err in log for err in ("Missing character:", "Overfull", "undefined references")):
            raise ValueError(f"Check layout and fonts in {work}/main.log")
        from pypdf import PdfReader
        doc = PdfReader(work / "main.pdf")
        if len(doc.pages) != len(pages) or len(doc.outline) != len(pages):
            raise ValueError(f"Check the number of pages and bookmarks in {stem}")
        for index, page in enumerate(doc.pages, 1):
            text = page.extract_text()
            if any(c in "\ufffd\u25a1" or (ord(c)<32 and not c.isspace()) for c in text):
                raise ValueError(f"Check text extraction on page {index} of {stem}")
        shutil.copyfile(work/"main.pdf", output/(stem+".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent/"tmp"/"supplements")
    parser.add_argument("--tex-only", action="store_true")
    args = parser.parse_args()
    build(args.output.resolve(), not args.tex_only)
