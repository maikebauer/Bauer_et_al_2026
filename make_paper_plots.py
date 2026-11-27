import json
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import math
import os
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba, LinearSegmentedColormap, LogNorm
from scipy.optimize import minimize
from scipy.stats import gaussian_kde, mannwhitneyu, fisher_exact, chi2_contingency, rankdata, spearmanr, wilcoxon, t as student_t, chi2 as chi2_dist
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.proportion import proportion_confint
from scipy.stats.contingency import odds_ratio as conditional_odds_ratio
from matplotlib.gridspec import GridSpec
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ELEvoHI'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'STRUDL_Tracking_Analysis'))
import helper_functions
import functions as elevohi_functions

def convert_time(time_data, format='%Y-%m-%dT%H:%MZ'):
    """Parse a timestamp string, or return pd.NaT if it does not parse."""

    try:
        converted_time = datetime.strptime(time_data, format)
    except (ValueError, TypeError):
        converted_time = pd.NaT

    return converted_time

def load_donki_data(file_path):
    """
    Load the matched DONKI CME analyses for 2024-05-01 to 2026-04-30, one per CME.

    Where a CME has both an 'LE' and an 'SH' analysis, the 'LE' one is kept.
    """

    donki_df = pd.read_json(file_path)

    time_columns = ['time21_5', 'submissionTime', 'earthArrivalTime', 'strudlFirstHItime']

    for time_col in time_columns:
        donki_df[time_col] = donki_df[time_col].apply(lambda x: convert_time(x, '%Y-%m-%dT%H:%MZ'))

    time_range = [datetime(2024,5,1,0,0,0), datetime(2026,4,30,23,59,59)]

    donki_df_filtered = donki_df[(donki_df['time21_5'] >= time_range[0]) & (donki_df['time21_5'] <= time_range[1])]
    donki_df_filtered = donki_df_filtered[donki_df_filtered['featureCode'] != 'TE']

    return donki_df_filtered.sort_values(by='featureCode', axis=0).drop_duplicates(subset='associatedActivityID')


# Set key -> (column of DONKI_cme_analyses_matched.json, how a CME qualifies).
VENN_SETS = {
    "V": ("couldBeInHI1AFov", "true"),
    "E": ("rinitCorrected", "notnull"),
    "A": ("arrivalEllipsePossibleCorrected", "true"),
    "S": ("associatedStrudlID", "notnull"),
    "I": ("hasEarthArrival", "true"),
}

VENN_SET_LABELS = {
    "D": "DONKI CMEs with LE entry",
    "V": "Visible in STEREO-A HI-1",
    "E": "Propagating in the ecliptic",
    "A": "ELEvo arrival possible",
    "S": "Matched to STRUDL detection",
    "I": "In situ arrival at L1",
}

# line style and hatch tell the sets apart where color fails, e.g. for colorblind readers
VENN_SET_STYLES = {
    "V": {"fill": "geosphere_midnight_green", "edge": "geosphere_midnight_green", "ls": "-", "hatch": None},
    "E": {"fill": "geosphere_violet", "edge": "geosphere_violet", "ls": "--", "hatch": None},
    "A": {"fill": "geosphere_orange", "edge": "geosphere_orange", "ls": "-", "hatch": "//"},
    "S": {"fill": "geosphere_lime", "edge": "geosphere_lime_shade", "ls": "-.", "hatch": None},
    "I": {"fill": "geosphere_purple", "edge": "geosphere_purple", "ls": ":", "hatch": "\\"},
}

VENN_V_RADIUS = 3.0           # fixes the overall scale of the layout
VENN_LABEL_CLEARANCE = 0.24   # data units a region needs to hold its count label

# solver starting point, found for the counts of the 2024-05-01 to 2026-04-30 period
VENN_REFERENCE_LAYOUT = {
    "V": (2.423, -0.216, 3.000),
    "E": (0.505, -0.028, 2.574),
    "A": (0.883, -0.404, 1.308),
    "S": (2.569, -0.636, 1.717),
    "I": (1.247, -1.606, 1.633),
}

def get_venn_set_masks(donki_df):
    """Boolean membership mask per VENN_SETS key."""

    masks = {}

    for key, (column, qualifies) in VENN_SETS.items():
        if qualifies == "true":
            masks[key] = donki_df[column].fillna(False).astype(bool)
        else:
            masks[key] = donki_df[column].notna()

    return masks

def get_venn_region_counts(donki_df):
    """
    Count the CMEs in every exclusive region of the five Venn sets.

    Returns
    -------
    tuple of dict
        (regions, totals). `regions` is keyed by the sets a CME belongs to in VEASI order
        (e.g. 'VEI'), with '' for CMEs in none of them. `totals` holds the per-set totals plus
        'D' for all CMEs.

    Raises
    ------
    ValueError
        If A is not contained in V and E, or S not in V. The layout solver assumes both.
    """

    masks = get_venn_set_masks(donki_df)

    outside = int((masks["A"] & ~(masks["V"] & masks["E"])).sum())
    if outside:
        raise ValueError(f"{outside} CMEs have arrivalEllipsePossibleCorrected but are not "
                         "both visible in HI1A and propagating in the ecliptic")

    outside = int((masks["S"] & ~masks["V"]).sum())
    if outside:
        raise ValueError(f"{outside} CMEs have a STRUDL match but are not visible in HI1A")

    region_key = pd.Series([""] * len(donki_df), index=donki_df.index)

    for key in VENN_SETS:
        region_key = region_key + np.where(masks[key], key, "")

    regions = {region: int(count) for region, count in region_key.value_counts().items()}

    totals = {key: int(mask.sum()) for key, mask in masks.items()}
    totals["D"] = len(donki_df)

    return regions, totals

def _venn_layout_from_params(params):
    """Unpack a solver parameter vector into {set key: (x, y, r)}, with V's radius pinned."""

    layout = {key: (float(params[3 * i]), float(params[3 * i + 1]), abs(float(params[3 * i + 2])))
              for i, key in enumerate(VENN_SETS)}
    layout["V"] = (layout["V"][0], layout["V"][1], VENN_V_RADIUS)

    return layout

def _venn_params_from_layout(layout):
    """Flatten a layout into a solver parameter vector."""

    return np.array([value for key in VENN_SETS for value in layout[key]], dtype=float)

def _venn_grid(n_points, extent):
    """Square sampling grid on [-extent, extent], as (X, Y, cell area)."""

    g = np.linspace(-extent, extent, n_points, dtype=np.float32)
    X, Y = np.meshgrid(g, g)

    return X, Y, float((g[1] - g[0]) ** 2)

def _venn_signed_distances(layout, grid):
    """Per circle, the distance of each grid cell inside (positive) or outside (negative) it."""

    X, Y = grid[0], grid[1]

    return {key: r - np.hypot(X - x, Y - y) for key, (x, y, r) in layout.items()}

def _venn_measure_regions(layout, grid):
    """
    Measure the regions a layout creates.

    Returns
    -------
    tuple of dict
        (areas, clearance), keyed by region as in `get_venn_region_counts`. Clearance is the
        room a region has for its count label.
    """

    signed_distance = _venn_signed_distances(layout, grid)
    keys = list(VENN_SETS)

    code = np.zeros(grid[0].shape, dtype=np.int32)

    for i, key in enumerate(keys):
        code |= (signed_distance[key] > 0).astype(np.int32) << i

    areas, clearance = {}, {}

    for value in np.unique(code):
        if value == 0:
            continue

        region = "".join(key for i, key in enumerate(keys) if value >> i & 1)
        inside = code == value
        areas[region] = float(inside.sum()) * grid[2]

        margin = np.minimum.reduce([signed_distance[key] if value >> i & 1 else -signed_distance[key]
                                    for i, key in enumerate(keys)])
        clearance[region] = float(margin[inside].max())

    return areas, clearance

def _venn_layout_cost(params, grid, log_targets):
    """
    Score a candidate layout.

    Region areas are matched to sqrt(N) up to a common factor, which keeps small regions
    readable while preserving size order. Missing or unwanted regions, cramped labels, and A or
    S escaping their containing circles are penalised.

    Returns
    -------
    tuple
        (cost, layout, areas, clearance, missing). A layout missing a wanted region scores
        above 1e3.
    """

    layout = _venn_layout_from_params(params)
    vx, vy, vr = layout["V"]
    ex, ey, er = layout["E"]
    ax, ay, ar = layout["A"]
    sx, sy, sr = layout["S"]

    containment = max(0.0, float(np.hypot(ax - vx, ay - vy)) + ar - vr + 0.08)
    containment += max(0.0, float(np.hypot(ax - ex, ay - ey)) + ar - er + 0.08)
    containment += max(0.0, float(np.hypot(sx - vx, sy - vy)) + sr - vr + 0.08)

    areas, clearance = _venn_measure_regions(layout, grid)

    missing = [region for region in log_targets if region not in areas]
    if missing:
        return 1e3 + 1e2 * len(missing) + 10.0 * containment, layout, areas, clearance, missing

    log_areas = {region: math.log(areas[region]) for region in log_targets}
    offset = np.mean([log_areas[region] - log_targets[region] for region in log_targets])

    area_err = sum((log_areas[region] - log_targets[region] - offset) ** 2 for region in log_targets)
    label_pen = sum(max(0.0, VENN_LABEL_CLEARANCE - clearance[region]) ** 2 * 50 for region in log_targets)
    extra_area = sum(area for region, area in areas.items() if region not in log_targets)

    cost = area_err + label_pen + 20.0 * extra_area + 50.0 * containment

    return cost, layout, areas, clearance, missing

def _venn_anneal(params, grid, log_targets, seed, n_iter, step, temperature):
    """
    Simulated annealing over the circle centres and radii.

    The proposal step is cut to a third after half the iterations, and the temperature decays
    by 0.9985 per iteration. Returns (best cost, best parameter vector).
    """

    rng = np.random.default_rng(seed)

    current = np.asarray(params, dtype=float)
    current_cost = _venn_layout_cost(current, grid, log_targets)[0]
    best_cost, best = current_cost, current.copy()

    for i in range(n_iter):
        scale = step if i < n_iter // 2 else step / 3.0
        trial = current + rng.normal(0, scale, current.size) * (rng.random(current.size) < 0.45)
        cost = _venn_layout_cost(trial, grid, log_targets)[0]

        if cost < current_cost or rng.random() < np.exp(-(cost - current_cost) / max(temperature, 1e-6)):
            current, current_cost = trial, cost

            if cost < best_cost:
                best_cost, best = cost, trial.copy()

        temperature *= 0.9985

    return best_cost, best

def solve_venn_layout(regions, n_restarts=6):
    """
    Find circle centres and radii that create exactly the regions in `regions`.

    Refines VENN_REFERENCE_LAYOUT first, then falls back to seeded restarts from a wider
    spread, so the same counts always give the same figure.

    Returns
    -------
    tuple
        (layout, areas, clearance) as in `_venn_measure_regions`.

    Raises
    ------
    RuntimeError
        If no attempt reproduces the wanted regions.
    """

    log_targets = {region: 0.5 * math.log(count) for region, count in regions.items() if region}
    search_grid = _venn_grid(160, 6.5)
    check_grid = _venn_grid(400, 6.5)
    reference = _venn_params_from_layout(VENN_REFERENCE_LAYOUT)

    attempts = [(reference, 0, 600, 0.04, 0.05)]

    for seed in range(n_restarts):
        start = reference + np.random.default_rng(1000 + seed).normal(0, 0.35, reference.size)
        attempts.append((start, seed, 2500, 0.14, 0.5))

    problems = []

    for start, seed, n_iter, step, temperature in attempts:
        _, params = _venn_anneal(start, search_grid, log_targets, seed, n_iter, step, temperature)
        _, layout, areas, clearance, missing = _venn_layout_cost(params, check_grid, log_targets)
        unwanted = [region for region, area in areas.items() if region not in log_targets and area > 0.02]
        problems = missing + unwanted

        if not problems:
            return layout, areas, clearance

    raise RuntimeError("no Venn layout found; regions wrong in the best attempt: " + ", ".join(problems))

def make_donki_venn_plot(donki_df, color_dict, font_params, SAVE_PLOT_PAPER_PATH):
    """
    Draw the Venn diagram of the DONKI CME categories, region areas approx. prop. to sqrt(N).

    Returns (regions, totals) as in `get_venn_region_counts`.
    """

    regions, totals = get_venn_region_counts(donki_df)
    layout, areas, clearance = solve_venn_layout(regions)

    # the DONKI circle must enclose all five sets, so its area is not proportional to sqrt(N)
    enclosing_radius = lambda c: max(np.hypot(c[0] - x, c[1] - y) + r for x, y, r in layout.values())
    donki_center = tuple(minimize(enclosing_radius, [0.0, 0.0], method="Nelder-Mead").x)

    area_per_sqrt_n = np.median([areas[region] / np.sqrt(regions[region])
                                 for region in areas if region in regions])
    donki_radius = np.sqrt((sum(areas.values()) + area_per_sqrt_n * np.sqrt(regions.get("", 1))) / np.pi)
    donki_radius = max(donki_radius, enclosing_radius(donki_center) + 0.3)

    label_extent = max(abs(donki_center[0]), abs(donki_center[1])) + donki_radius + 0.2
    label_grid = _venn_grid(1300, label_extent)
    X, Y = label_grid[0], label_grid[1]

    signed_distance = _venn_signed_distances(layout, label_grid)
    signed_distance["D"] = donki_radius - np.hypot(X - donki_center[0], Y - donki_center[1])

    label_pos = {}

    for region in regions:
        margin = np.minimum.reduce([signed_distance["D"]]
                                   + [signed_distance[key] if key in region else -signed_distance[key]
                                      for key in layout])
        flat = int(np.argmax(margin))

        if margin.flat[flat] <= 0:
            raise RuntimeError(f"region {region!r} is missing from the solved layout")

        label_pos[region] = (float(X.flat[flat]), float(Y.flat[flat]))

    def set_style(key, fill_alpha):
        style = VENN_SET_STYLES[key]
        return dict(fc=to_rgba(color_dict[style["fill"]], fill_alpha), ec=color_dict[style["edge"]],
                    ls=style["ls"], hatch=style["hatch"], hatch_linewidth=0.8, lw=2.2)

    figsize = (9, 10.5)
    font_params = _fonts_for_width(font_params, figsize[0])
    fig, ax = plt.subplots(figsize=figsize)

    ax.add_patch(Circle(donki_center, donki_radius, fc=to_rgba("0.6", 0.06), ec="0.6", lw=2))

    for key, (x, y, r) in layout.items():
        ax.add_patch(Circle((x, y), r, **set_style(key, 0.12)))

    for region, (x, y) in label_pos.items():
        fontsize = font_params['heading_fontsize' if not region or clearance[region] > 0.33
                               else 'legend_fontsize']
        ax.text(x, y, regions[region], ha="center", va="center", fontsize=fontsize, color="0.1",
                path_effects=[pe.withStroke(linewidth=3, foreground="white")])

    handles = [Patch(fc=to_rgba("0.6", 0.2), ec="0.6", label=f"{VENN_SET_LABELS['D']} (N = {totals['D']})")]
    handles += [Patch(**set_style(key, 0.3), label=f"{VENN_SET_LABELS[key]} (N = {totals[key]})")
                for key in layout]

    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), frameon=False,
              fontsize=font_params['legend_fontsize'], handlelength=3, handleheight=1.4)

    ax.set_xlim(donki_center[0] - donki_radius - 0.2, donki_center[0] + donki_radius + 0.2)
    ax.set_ylim(donki_center[1] - donki_radius - 0.2, donki_center[1] + donki_radius + 0.2)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout()

    plt.savefig(SAVE_PLOT_PAPER_PATH + 'donki_categories_venn.pdf', bbox_inches='tight')
    plt.savefig(SAVE_PLOT_PAPER_PATH + 'donki_categories_venn.png', bbox_inches='tight')
    plt.close()

    return regions, totals

def cliffs_delta_with_ci(sample_tp, sample_fn, u_statistic, rng, n_bootstrap=4000):
    """
    Cliff's delta of TP against FN, with a percentile bootstrap interval.

    Positive when a random TP tends to exceed a random FN. Reported beside the p-value because
    the groups are very unevenly sized. Derived from the Mann-Whitney U so effect size and test
    agree; `u_statistic` must come from `mannwhitneyu(sample_fn, sample_tp)`, FN first, or the
    sign flips.

    Returns (delta, 2.5th percentile, 97.5th percentile).
    """
    pair_count = len(sample_fn) * len(sample_tp)
    delta = 1.0 - 2.0 * u_statistic / pair_count

    bootstrap_deltas = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        resampled_tp = rng.choice(sample_tp, len(sample_tp), replace=True)
        resampled_fn = rng.choice(sample_fn, len(sample_fn), replace=True)
        bootstrap_u, _ = mannwhitneyu(resampled_fn, resampled_tp, alternative='two-sided')
        bootstrap_deltas[i] = 1.0 - 2.0 * bootstrap_u / pair_count

    return (float(delta), float(np.percentile(bootstrap_deltas, 2.5)),
            float(np.percentile(bootstrap_deltas, 97.5)))


def _overlapping_cme_ids(overlaps_path, overlap_coefficient=0.1, overlap_minutes=80,
                         elongation_separation=helper_functions.ELONGATION_SEPARATION_DEG):
    """
    Flag CMEs that shared the HI-1A field with another closely enough to be obscured.

    A pair is flagged when it shares at least `overlap_coefficient` of position angles for at
    least `overlap_minutes`, with a median elongation separation of at most
    `elongation_separation` (one STRUDL annotation width, below which both fronts fall in the
    same mask). Shared by the false-negative and forecast-error figures.

    Returns
    -------
    dict
        `overlapping_ids`, the three criteria, and the pair and CME counts.

    Raises
    ------
    RuntimeError
        If the overlaps file predates the elongation separation criterion.
    """

    overlaps_df = pd.read_json(overlaps_path)
    if 'medianElongationSeparation' not in overlaps_df.columns:
        raise RuntimeError(f"{overlaps_path} predates the elongation separation criterion; "
                           "re-run get_hi1a_overlaps in run_pre_fitting_pipeline.py")

    # an all-null column has object dtype, which cannot be compared against a float
    separation = pd.to_numeric(overlaps_df['medianElongationSeparation'], errors='coerce')

    # a pair that never shared a position angle has NaN separation and fails, as it should
    flagged = ((overlaps_df['medianOverlapCoefficient'] >= overlap_coefficient)
               & (overlaps_df['sharedWindowMinutes'] >= overlap_minutes)
               & (separation <= elongation_separation))
    overlapping_ids = set(overlaps_df.loc[flagged, 'cmeIdA']) | set(overlaps_df.loc[flagged, 'cmeIdB'])

    return {'overlapping_ids': overlapping_ids,
            'overlap_coefficient': overlap_coefficient,
            'overlap_minutes': overlap_minutes,
            'elongation_separation': elongation_separation,
            'n_overlapping_pairs': int(flagged.sum()),
            'n_overlapping_cmes': len(overlapping_ids)}


def _fn_analysis_populations(donki_df, strudl_cmes_path, overlaps_path,
                             overlap_coefficient=0.1, overlap_minutes=80,
                             elongation_separation=helper_functions.ELONGATION_SEPARATION_DEG):
    """
    Build the detected (TP) and missed (FN) populations of the HI-1A-visible CMEs.

    Uses the raw DONKI parameters, not the ecliptic-corrected ones, since the question is what
    the instrument saw. Queries JPL Horizons, so compute once and share.

    Returns
    -------
    dict
        `visible` (with `phi`, `phiSigned`, `absLatitude` and `overlapping` added),
        `populations` with 'TP' and 'FN' frames, `false_positives`, `n_strudl_tracks`, and the
        overlap criteria and counts.
    """

    visible = donki_df[donki_df['couldBeInHI1AFov'].fillna(False).astype(bool)].copy()

    sta_lon = helper_functions.get_stereo_heeq_lon(list(visible['time21_5']), sc='A')
    # phiSigned is positive when the CME apex sits at a lower HEEQ longitude than STEREO-A
    visible['phi'], visible['phiSigned'] = elevohi_functions.phi_from_longitudes(
        sta_lon, visible['longitude'].to_numpy(float))
    visible['absLatitude'] = visible['latitude'].abs()

    overlaps = _overlapping_cme_ids(overlaps_path, overlap_coefficient=overlap_coefficient,
                                    overlap_minutes=overlap_minutes,
                                    elongation_separation=elongation_separation)
    visible['overlapping'] = visible['associatedActivityID'].isin(overlaps['overlapping_ids'])

    strudl_df = pd.read_json(strudl_cmes_path)
    false_positives = set(strudl_df['track_key']) - set(donki_df['associatedStrudlID'].dropna())

    is_true_positive = visible['associatedStrudlID'].notna()

    return {'visible': visible,
            'populations': {'TP': visible[is_true_positive], 'FN': visible[~is_true_positive]},
            'false_positives': false_positives,
            'n_strudl_tracks': int(len(strudl_df)),
            'overlap_coefficient': overlaps['overlap_coefficient'],
            'overlap_minutes': overlaps['overlap_minutes'],
            'elongation_separation': overlaps['elongation_separation'],
            'n_overlapping_pairs': overlaps['n_overlapping_pairs'],
            'n_overlapping_cmes': overlaps['n_overlapping_cmes']}


def _fn_analysis_summary(prepared):
    """Population counts and overlap criteria, with an empty `panels` dict for the figure to fill."""

    populations = prepared['populations']

    return {'n_tp': int(len(populations['TP'])), 'n_fn': int(len(populations['FN'])),
            'n_fp': int(len(prepared['false_positives'])),
            'n_strudl_tracks': prepared['n_strudl_tracks'],
            'overlap_coefficient': prepared['overlap_coefficient'],
            'overlap_minutes': prepared['overlap_minutes'],
            'elongation_separation': float(prepared['elongation_separation']),
            'n_overlapping_pairs': prepared['n_overlapping_pairs'],
            'n_overlapping_cmes': prepared['n_overlapping_cmes'],
            'panels': {}}


def _format_p(p_value):
    """p-value in scientific notation without exponent padding, e.g. 5.9e-4."""

    mantissa, exponent = f'{p_value:.1e}'.split('e')
    return f'{mantissa}e{int(exponent)}'


# height above the axes, in axes units, of a legend placed over a panel
_LEGEND_ABOVE_Y = 0.04


def _outline(stroke, lw):
    """Path effect outlining a width-`lw` line in `stroke`, or None when `stroke` is None."""

    return None if stroke is None else [pe.Stroke(linewidth=lw + 1.5, foreground=stroke), pe.Normal()]


def _plot_kde_panel(ax, populations, colors, strokes, key, xlabel, unit, clip_display, font_params,
                    rng, annotate=True):
    """
    Draw the TP and FN densities of `key` and test their difference.

    Both curves share one normalisation, so their relative height survives. `clip_display` cuts
    the x-axis at the 99th percentile for long-tailed quantities. `rng` is shared across panels,
    so panels must be drawn in a fixed order for reproducible intervals.

    Returns
    -------
    dict
        Both medians, the Mann-Whitney `u` and `p`, and Cliff's `delta` with its interval.
    """

    values = {cls: populations[cls][key].to_numpy(dtype=float) for cls in ('TP', 'FN')}

    low = min(v.min() for v in values.values())
    high = max(v.max() for v in values.values())
    pad = 0.1 * (high - low)
    lower = max(low - pad, 0.0) if low >= 0.0 else low - pad
    x_grid = np.linspace(lower, high + pad, 400)

    curves = {cls: gaussian_kde(values[cls])(x_grid) for cls in ('TP', 'FN')}
    peak = max(curve.max() for curve in curves.values())

    for cls in ('TP', 'FN'):
        v = values[cls]
        ax.plot(x_grid, curves[cls] / peak, color=colors[cls], lw=2,
                path_effects=_outline(strokes[cls], 2.0))
        ax.axvline(np.median(v), color=colors[cls], ls='--', lw=1.5,
                   label=f'Median {cls}: {np.median(v):.0f}{unit}',
                   path_effects=_outline(strokes[cls], 1.5))

    u_statistic, p_value = mannwhitneyu(values['FN'], values['TP'], alternative='two-sided')
    delta, delta_low, delta_high = cliffs_delta_with_ci(values['TP'], values['FN'],
                                                        u_statistic, rng)

    ax.set_xlabel(xlabel, fontsize=font_params['label_fontsize'])
    ax.set_ylabel('Normalized density', fontsize=font_params['label_fontsize'])
    ax.tick_params(labelsize=font_params['ticks_fontsize'])
    ax.set_ylim(0.0, 1.05)
    upper = high + pad
    if clip_display:
        upper = min(upper, np.percentile(np.concatenate(list(values.values())), 99))
    ax.set_xlim(lower, upper)
    if annotate:
        # zero padding puts the first handle on the axes edge
        ax.legend(fontsize=font_params['annotation_fontsize'], loc='lower left',
                  bbox_to_anchor=(0.0, 1.0 + _LEGEND_ABOVE_Y), ncol=1, frameon=False,
                  handlelength=1.5, columnspacing=1.0, borderpad=0.0, borderaxespad=0.0)
    ax.spines[['top', 'right']].set_visible(False)

    return {'median_tp': float(np.median(values['TP'])), 'median_fn': float(np.median(values['FN'])),
            'u': float(u_statistic), 'p': float(p_value),
            'delta': delta, 'delta_ci_low': delta_low, 'delta_ci_high': delta_high}


def _unadjusted_overlap_odds(populations):
    """
    Detection odds of overlapping against non-overlapping CMEs, without adjustment.

    Returns
    -------
    dict
        The four cell counts, the conditional odds ratio with its interval, and Fisher's exact `p`.
    """

    counts = {cls: (int(populations[cls]['overlapping'].sum()),
                    int((~populations[cls]['overlapping'].astype(bool)).sum()))
              for cls in ('TP', 'FN')}
    table = [list(counts['TP']), list(counts['FN'])]
    _, p_value = fisher_exact(table)
    # the conditional estimate and its exact interval are the pair that matches Fisher's exact p
    result = conditional_odds_ratio(table)
    interval = result.confidence_interval(0.95)

    return {'tp_overlapping': counts['TP'][0], 'tp_not_overlapping': counts['TP'][1],
            'fn_overlapping': counts['FN'][0], 'fn_not_overlapping': counts['FN'][1],
            'odds_ratio': float(result.statistic), 'odds_ratio_ci_low': float(interval.low),
            'odds_ratio_ci_high': float(interval.high), 'p': float(p_value)}


# (model term, forest-plot label) of the continuous quantities, scaled per interquartile range
_DETECTION_MODEL_COVARIATES = (('log_speed', 'Speed'), ('half_width', 'Half-width'),
                               ('abs_latitude', '|Latitude|'))
# sum coding compares each separation bin with the average bin, the model's analogue of the
# bin-against-the-rest odds ratios in panel (c)
_SEPARATION_TERM = 'C(separation_bin, Sum)'
_DETECTION_MODEL_TERMS = ('overlap', 'log_speed', 'half_width', 'abs_latitude', _SEPARATION_TERM)


def _detection_model(visible, separation_bins):
    """
    Fit detection against overlap and the quantities of panels (a) to (d) in one logistic model.

    Speed enters as its logarithm because it is right-skewed. Signed separation enters in the
    bins of panel (c); CMEs in its sparse bins are left out, as in its homogeneity test. A refit
    with spline speed and half-width checks that the overlap odds ratio does not hinge on linear
    effects.

    Returns
    -------
    dict
        Adjusted `overlap` odds ratio, interval and likelihood-ratio `p`; per-IQR odds ratios of
        each continuous covariate with its `quartiles`; per non-sparse bin of `separation_bins`,
        its odds ratio against the average bin; the separation likelihood-ratio `p`;
        `overlap_spline`; and the sample size and number of model parameters.
    """

    edges = np.array([b['low'] for b in separation_bins] + [separation_bins[-1]['high']])
    phi = visible['phiSigned'].to_numpy(float)
    # side='right' with a clip puts phi = +180 in the last bin, as np.histogram does in panel (c)
    separation_bin = np.clip(np.searchsorted(edges, phi, side='right') - 1, 0, len(separation_bins) - 1)
    kept = ~np.array([separation_bins[i]['sparse'] for i in separation_bin])

    data = pd.DataFrame({'detected': visible['associatedStrudlID'].notna().astype(int).to_numpy(),
                         'overlap': visible['overlapping'].astype(int).to_numpy(),
                         'log_speed': np.log(visible['speed'].to_numpy(float)),
                         'half_width': visible['halfAngle'].to_numpy(float),
                         'abs_latitude': visible['absLatitude'].to_numpy(float),
                         'separation_bin': separation_bin})[kept]

    def fit(terms):
        return smf.logit('detected ~ ' + ' + '.join(terms), data).fit(disp=0)

    full = fit(_DETECTION_MODEL_TERMS)

    def likelihood_ratio_p(dropped):
        reduced = fit([term for term in _DETECTION_MODEL_TERMS if term not in dropped])
        return float(chi2_dist.sf(2 * (full.llf - reduced.llf), full.df_model - reduced.df_model))

    def odds_ratio(result, contrast, scale=1.0):
        test = result.t_test(contrast)
        low, high = np.asarray(test.conf_int()).ravel()
        return {'odds_ratio': float(np.exp(scale * np.asarray(test.effect).item())),
                'ci_low': float(np.exp(scale * low)), 'ci_high': float(np.exp(scale * high))}

    # sum coding drops the last bin, whose effect is minus the sum of the others
    levels = sorted(data['separation_bin'].unique())
    names = [name for name in full.params.index if name.startswith(_SEPARATION_TERM)]
    separation = []
    for level in levels:
        contrast = pd.Series(0.0, index=full.params.index)
        if level == levels[-1]:
            contrast[names] = -1.0
        else:
            contrast[f'{_SEPARATION_TERM}[S.{level}]'] = 1.0
        separation.append({'low': separation_bins[level]['low'],
                           'high': separation_bins[level]['high'],
                           **odds_ratio(full, contrast.to_numpy()[None, :])})

    # centred bases, since uncentred ones sum to the intercept and stall the fit
    spline = smf.logit("detected ~ overlap + cr(log_speed, df=3, constraints='center') + "
                       "cr(half_width, df=3, constraints='center') + "
                       f'abs_latitude + {_SEPARATION_TERM}', data).fit(disp=0)

    return {'overlap': {**odds_ratio(full, 'overlap'), 'p': likelihood_ratio_p(['overlap'])},
            'covariates': {term: {**odds_ratio(full, term, np.subtract(
                                      *np.percentile(data[term], [75, 25]))),
                                  'p': likelihood_ratio_p([term]),
                                  'quartiles': tuple(np.percentile(data[term], [25, 75]))}
                           for term, _ in _DETECTION_MODEL_COVARIATES},
            'separation': separation,
            'separation_p': likelihood_ratio_p([_SEPARATION_TERM]),
            'overlap_spline': odds_ratio(spline, 'overlap'),
            'n': int(len(data)), 'n_detected': int(data['detected'].sum()),
            'n_parameters': int(full.df_model),
            'n_sparse_dropped': int((~kept).sum())}


def _signed_degrees(angle):
    """An angle in whole degrees with an explicit sign, except for zero."""

    return '0°' if angle == 0 else f'{angle:+.0f}°'


def _bracket_below_ticks(ax, x_start, x_end, label, tick_labels, font_params, gap=0.04,
                         height=0.03):
    """Label the columns from `x_start` to `x_end` with a bracket below their `tick_labels`."""

    fig = ax.figure
    fig.canvas.draw()
    to_axes = ax.transAxes.inverted()
    bottom = min(to_axes.transform(t.get_window_extent(fig.canvas.get_renderer()))[0, 1]
                 for t in tick_labels)
    y = bottom - gap
    ax.plot([x_start, x_start, x_end, x_end], [y + height, y, y, y + height], color='black',
            lw=1.0, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(0.5 * (x_start + x_end), y - 0.5 * gap, label, ha='center', va='top',
            transform=ax.get_xaxis_transform(), fontsize=font_params['label_fontsize'])


def _plot_overlap_panel(ax, prepared, separation_bins, color_dict, font_params, annotate=True):
    """
    Draw the detection odds ratio of overlap, unadjusted and adjusted, beside the model's covariates
    and the separation bins of panel (c).

    Returns
    -------
    dict
        `_unadjusted_overlap_odds` plus `adjusted`, the result of `_detection_model`.
    """

    summary = _unadjusted_overlap_odds(prepared['populations'])
    model = _detection_model(prepared['visible'], separation_bins)
    summary['adjusted'] = model

    dark = color_dict['geosphere_midnight_green']
    columns = [('Overlap (unadjusted)', summary['odds_ratio'], summary['odds_ratio_ci_low'],
                summary['odds_ratio_ci_high']),
               ('Overlap (adjusted)', model['overlap']['odds_ratio'], model['overlap']['ci_low'],
                model['overlap']['ci_high'])]
    columns += [(f'{label} (per IQR)', model['covariates'][term]['odds_ratio'],
                 model['covariates'][term]['ci_low'], model['covariates'][term]['ci_high'])
                for term, label in _DETECTION_MODEL_COVARIATES]

    fitted = {(b['low'], b['high']): b for b in model['separation']}
    n_factors = len(columns)
    for b in separation_bins:
        label = f"{_signed_degrees(b['low'])} to {_signed_degrees(b['high'])}"
        estimate = fitted.get((b['low'], b['high']))
        columns.append((label, *((estimate['odds_ratio'], estimate['ci_low'], estimate['ci_high'])
                                 if estimate else (None, None, None))))

    # an empty slot sets the separation bins apart from the other factors
    positions = np.array([i if i < n_factors else i + 1 for i in range(len(columns))])
    for i, (x, (_, value, low, high)) in enumerate(zip(positions, columns)):
        if value is None:
            ax.text(x, 1.0, 'sparse', ha='center', va='center', rotation=90, color='0.5',
                    fontsize=font_params['annotation_fontsize'])
            continue
        ax.plot([x, x], [low, high], color=dark, lw=1.5)
        overlap_column = i < 2
        ax.plot(x, value, 'D' if overlap_column else 'o', ms=12 if overlap_column else 13,
                markerfacecolor=color_dict['geosphere_midnight_green_40'], markeredgecolor=dark,
                markeredgewidth=1.5)

    ax.axhline(1.0, color='0.5', ls='--', lw=1.0, zorder=0)
    ax.axvline(n_factors, color='0.8', lw=1.0, zorder=0)

    ax.set_yscale('log')
    powers = np.arange(-3, 3)
    ax.set_yticks(2.0 ** powers)
    ax.set_yticklabels(['1' if p == 0 else (f'{2 ** p:g}' if p > 0 else f'1/{2 ** -p:g}')
                        for p in powers])
    ax.minorticks_off()
    ax.set_ylim(2.0 ** -3.3, 2.0 ** 2.6)
    ax.set_xticks(positions)
    ax.set_xticklabels([column[0] for column in columns], rotation=35, ha='right',
                       rotation_mode='anchor', fontsize=font_params['ticks_fontsize'])
    ax.set_xlim(positions[0] - 0.6, positions[-1] + 0.6)
    ax.set_ylabel('Detection Odds Ratio', fontsize=font_params['label_fontsize'])
    ax.tick_params(axis='y', labelsize=font_params['ticks_fontsize'])
    ax.spines[['top', 'right']].set_visible(False)
    _bracket_below_ticks(ax, positions[n_factors], positions[-1], 'CME–STEREO-A separation $\\phi$',
                         ax.get_xticklabels()[n_factors:], font_params)

    return summary


# every figure is printed at the full text width of the paper, about 17 cm
PRINT_WIDTH_IN = 6.7


def _fonts_for_width(font_params, width_in):
    """Copy of `font_params`, given in printed points, scaled for a figure `width_in` inches wide."""

    return {name: size * width_in / PRINT_WIDTH_IN for name, size in font_params.items()}


def _population_legend(fig, populations, colors, strokes, font_params, y=0.99):
    """Add a figure-wide legend naming each population and its size."""

    handles = [Patch(facecolor=colors[cls], edgecolor=strokes[cls],
                     lw=0.0 if strokes[cls] is None else 1.0,
                     label=f'{cls} (N = {len(populations[cls])})')
               for cls in ('TP', 'FN')]

    return fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, y), ncol=2,
                      frameon=False, fontsize=font_params['legend_fontsize'])


def _place_panel_letters(fig, panels, font_params, pad=0.012):
    """
    Label (axes, letter) pairs in figure coordinates, aligned by row and by first grid column.

    Per-axes placement would misalign a square polar panel against a rectangular one above it.
    Positions are read from the axes directly, which holds only because no layout engine moves
    them afterwards. A legend or text above an axes raises its row's letters clear of it.
    """

    renderer = fig.canvas.get_renderer()

    def top(ax):
        above = [artist for artist in [ax.get_legend(), *ax.texts] if artist is not None]
        return max([ax.get_position().y1] +
                   [artist.get_window_extent(renderer).transformed(fig.transFigure.inverted()).y1
                    for artist in above])

    boxes = [(ax.get_position(), top(ax), ax.get_subplotspec().colspan.start, letter)
             for ax, letter in panels]

    left_edge = {}
    for box, _, column, _ in boxes:
        left_edge[column] = min(left_edge.get(column, box.x0), box.x0)

    top_edge = {}
    for box, panel_top, _, _ in boxes:
        key = round(box.y1, 2)
        top_edge[key] = max(top_edge.get(key, panel_top), panel_top)

    for box, _, column, letter in boxes:
        fig.text(left_edge[column], top_edge[round(box.y1, 2)] + pad, f'({letter})',
                 va='bottom', ha='left', fontweight='bold',
                 fontsize=font_params['heading_fontsize'])


# polar panel geometry, in units of the wedge ring's outer radius
_R_SUN = 0.30
_R_RING_INNER = 0.42
_R_RING_WIDTH = 0.58
_R_SPACECRAFT = 1.09
_R_LIMIT = 1.15


def detection_odds_colormap(color_dict):
    """Diverging colormap for the detection-odds wedges, neutral grey at an odds ratio of one."""

    return LinearSegmentedColormap.from_list(
        'detection_odds',
        [color_dict['geosphere_midnight_green_70'], '#EEEEEE', color_dict['geosphere_lime']])


def binned_detection_odds(populations, key, edges, min_expected_detections=5.0):
    """
    Odds that STRUDL detected a CME in each bin of `key`, against the rest of the sample.

    Each bin is scored on [[tp_in, fn_in], [tp_out, fn_out]]. A bin expecting fewer than
    `min_expected_detections` detections under the overall rate is flagged `sparse` and left
    uncoloured. The cut uses expected, not observed, counts so it cannot see the result it
    gates. Five is Cochran's rule for the chi-squared test in `detection_homogeneity_test`.

    Returns
    -------
    list of dict
        Per bin: `low`, `high`, `nTp`, `nFn`, `expectedTp`, the conditional `oddsRatio` with
        `ciLow`/`ciHigh`, `p`, `sparse`, and `oddsRatioPlot`. The last adds the Haldane-Anscombe
        half to every cell so a bin with no detection still has a finite log for colouring.

    Raises
    ------
    ValueError
        If any value falls outside `edges`.
    """

    values = {cls: populations[cls][key].to_numpy(dtype=float) for cls in ('TP', 'FN')}
    counts = {cls: np.histogram(values[cls], bins=edges)[0] for cls in ('TP', 'FN')}

    for cls in ('TP', 'FN'):
        if int(counts[cls].sum()) != len(values[cls]):
            raise ValueError(f"{len(values[cls]) - int(counts[cls].sum())} {cls} values of "
                             f"'{key}' fall outside [{edges[0]}, {edges[-1]}]")

    totals = {cls: int(counts[cls].sum()) for cls in ('TP', 'FN')}
    detection_rate = totals['TP'] / (totals['TP'] + totals['FN'])
    bins = []

    for i in range(len(edges) - 1):
        tp_in, fn_in = int(counts['TP'][i]), int(counts['FN'][i])
        tp_out, fn_out = totals['TP'] - tp_in, totals['FN'] - fn_in

        table = [[tp_in, fn_in], [tp_out, fn_out]]
        _, p_value = fisher_exact(table)
        odds_ratio_result = conditional_odds_ratio(table)
        odds_ratio_ci = odds_ratio_result.confidence_interval(0.95)

        # in an empty bin the correction alone would give the ratio of the population sizes
        corrected = (float('nan') if tp_in + fn_in == 0 else
                     ((tp_in + 0.5) * (fn_out + 0.5)) / ((fn_in + 0.5) * (tp_out + 0.5)))

        expected_tp = (tp_in + fn_in) * detection_rate

        bins.append({'low': float(edges[i]), 'high': float(edges[i + 1]),
                     'nTp': tp_in, 'nFn': fn_in, 'expectedTp': float(expected_tp),
                     'oddsRatio': float(odds_ratio_result.statistic),
                     'oddsRatioPlot': float(corrected),
                     'ciLow': float(odds_ratio_ci.low), 'ciHigh': float(odds_ratio_ci.high),
                     'p': float(p_value),
                     'sparse': bool(expected_tp < min_expected_detections)})

    return bins


def detection_homogeneity_test(bins):
    """
    Chi-squared test of whether the detected fraction varies across the non-sparse bins.

    Returns (chi2, p, dof), all NaN and dof 0 when fewer than two bins remain.
    """

    table = np.array([[b['nTp'], b['nFn']] for b in bins if not b['sparse']], dtype=float)

    # all-zero rows break the expected frequencies; drop them whatever the sparsity threshold
    if table.size:
        table = table[table.sum(axis=1) > 0]

    if table.shape[0] < 2 or not table.sum(axis=0).all():
        return float('nan'), float('nan'), 0

    chi2, p_value, dof, _ = chi2_contingency(table)

    return float(chi2), float(p_value), int(dof)


def _check_bin_width(bin_width_deg):
    """
    Raise ValueError unless `bin_width_deg` divides both 360 and 180 exactly.

    A bin straddling +-180 deg of separation or a pole would split one continuous range in two.
    """

    for span in (360.0, 180.0):
        if abs(round(span / bin_width_deg) - span / bin_width_deg) > 1e-9:
            raise ValueError(f'bin_width_deg={bin_width_deg} does not divide {span:.0f} deg '
                             'exactly, so a bin would straddle the end of the range')


def _detection_bin_edges(bin_width_deg):
    """Signed-separation and latitude bin edges, as (phiSigned, latitude)."""

    return (np.linspace(-180.0, 180.0, int(round(360.0 / bin_width_deg)) + 1),
            np.linspace(-90.0, 90.0, int(round(180.0 / bin_width_deg)) + 1))


DETECTION_BIN_WIDTHS = (10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0)


def detection_bin_width_sensitivity(populations, widths=DETECTION_BIN_WIDTHS,
                                    min_expected_detections=5.0, verbose=False):
    """
    Repeat `detection_homogeneity_test` across bin widths.

    Narrow bins resolve more structure but drop more sparse bins from the test, so the result
    to quote is whether the structure holds across widths.

    Returns
    -------
    dict
        Per quantity ('phiSigned', 'latitude'), one record per width: `bin_width_deg`, `chi2`,
        `dof`, `p`, `n_bins`, `n_sparse`, `n_discarded` (CMEs dropped as sparse) and
        `discarded_deg`.
    """

    scan = {'phiSigned': [], 'latitude': []}

    for width in widths:
        _check_bin_width(width)
        edges = dict(zip(('phiSigned', 'latitude'), _detection_bin_edges(width)))

        for key in scan:
            bins = binned_detection_odds(populations, key, edges[key], min_expected_detections)
            chi2, p_value, dof = detection_homogeneity_test(bins)
            sparse = [b for b in bins if b['sparse']]

            scan[key].append({'bin_width_deg': float(width), 'chi2': chi2, 'dof': dof,
                              'p': p_value, 'n_bins': len(bins), 'n_sparse': len(sparse),
                              'n_discarded': int(sum(b['nTp'] + b['nFn'] for b in sparse)),
                              'discarded_deg': float(sum(b['high'] - b['low'] for b in sparse))})

    if verbose:
        print('\nbin width sensitivity of the detection homogeneity test:')
        print(f"  {'quantity':11s} {'width':>6s} {'bins':>5s} {'sparse':>7s} {'dropped':>8s} "
              f"{'chi2':>7s} {'dof':>4s} {'p':>8s}")
        for key, records in scan.items():
            for r in records:
                print(f"  {key:11s} {r['bin_width_deg']:6.0f} {r['n_bins']:5d} {r['n_sparse']:7d} "
                      f"{r['n_discarded']:8d} {r['chi2']:7.2f} {r['dof']:4d} {r['p']:8.4f}")

    return scan


def _draw_sun_disc(ax, color_dict):
    """Draw the Sun at the centre of a polar panel."""

    theta = np.linspace(-np.pi, np.pi, 181)
    # a polygon closed over a full turn seams across the disc, so the rim is drawn separately
    ax.fill_between(theta, 0.0, _R_SUN, color=color_dict['geosphere_yellow'], lw=0.0, zorder=3)
    ax.plot(theta, np.full_like(theta, _R_SUN), color=color_dict['geosphere_orange'], lw=1.2,
            zorder=4)


def _draw_odds_wedges(ax, bins, cmap, norm):
    """Draw one wedge per bin, coloured by log2 odds ratio; sparse bins grey and hatched."""

    centres = np.deg2rad([0.5 * (b['low'] + b['high']) for b in bins])
    widths = np.deg2rad([b['high'] - b['low'] for b in bins])
    facecolors = ['0.85' if b['sparse'] else cmap(norm(np.log2(b['oddsRatioPlot'])))
                  for b in bins]

    wedges = ax.bar(centres, height=_R_RING_WIDTH, width=widths, bottom=_R_RING_INNER,
                    color=facecolors, edgecolor='white', lw=0.6, zorder=2)

    # a hatch takes the edge colour, so a sparse wedge needs a darker edge
    for wedge, record in zip(wedges, bins):
        if record['sparse']:
            wedge.set_hatch('///')
            wedge.set_edgecolor('0.45')


_MAX_POLAR_TICK_LABELS = 12


def _bin_edge_ticks(bins, full_turn):
    """
    Angular ticks on the bin boundaries, as (ticks, labelled flag per tick).

    `full_turn` drops the last boundary, which repeats the first. Past _MAX_POLAR_TICK_LABELS
    ticks only every second one is labelled, counted from the tick nearest zero so the reference
    direction keeps its label.
    """

    ticks = np.array([b['low'] for b in bins] + ([] if full_turn else [bins[-1]['high']]))
    step = 2 if len(ticks) > _MAX_POLAR_TICK_LABELS else 1
    anchor = int(np.argmin(np.abs(ticks)))

    return ticks, [(i - anchor) % step == 0 for i in range(len(ticks))]


def _finish_polar_panel(ax, font_params):
    """Set the radial limits and hide the spines and grid of a polar panel."""

    ax.set_ylim(0.0, _R_LIMIT)
    ax.set_yticks([])
    # hidden by colour, since a polar axes recomputes spine visibility as it draws
    for spine in ax.spines.values():
        spine.set_color('none')
    ax.grid(False)
    ax.tick_params(axis='x', labelsize=font_params['ticks_fontsize'], pad=2)


def plot_separation_polar_panel(ax, bins, cmap, norm, color_dict, font_params):
    """
    Draw the detection odds by signed separation from STEREO-A, viewed from solar north.

    The angle is phi = wrap180(sta_lon - cme_lon), zero along the Sun-STEREO-A line and growing
    clockwise, so HEEQ longitude grows counter-clockwise.
    """

    ax.set_theta_zero_location('S')
    ax.set_theta_direction(-1)

    _draw_odds_wedges(ax, bins, cmap, norm)
    _draw_sun_disc(ax, color_dict)

    ax.plot([0.0], [_R_SPACECRAFT], marker='^', ms=14, color='black', clip_on=False, zorder=4)

    # wrapped onto [0, 360): a negative tick widens the axis past a full turn
    ticks, labelled = _bin_edge_ticks(bins, full_turn=True)
    labels = [('STEREO-A' if t == 0.0 else
               ('±180°' if t == -180.0 else f'{t:+.0f}°')) if show else ''
              for t, show in zip(ticks, labelled)]
    ax.set_thetagrids(ticks % 360.0, labels)

    _finish_polar_panel(ax, font_params)


def plot_latitude_polar_panel(ax, bins, cmap, norm, color_dict, font_params):
    """
    Draw the detection odds by latitude, seen edge-on with north up.

    Only one limb is drawn, since the other would be its mirror image.
    """

    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    ax.set_thetamin(-90.0)
    ax.set_thetamax(90.0)

    ax.plot([0.0, 0.0], [0.0, _R_LIMIT], color='0.4', ls='--', lw=1.2, zorder=1)

    _draw_odds_wedges(ax, bins, cmap, norm)
    _draw_sun_disc(ax, color_dict)

    # signed, unlike the separation panel: wrapped angles would fall outside the sector
    ticks, labelled = _bin_edge_ticks(bins, full_turn=False)
    labels = [('0°' if t == 0.0 else f'{t:+.0f}°') if show else ''
              for t, show in zip(ticks, labelled)]
    ax.set_thetagrids(ticks, labels)

    _finish_polar_panel(ax, font_params)


def make_strudl_fn_analysis_plot_v2(prepared, color_dict, font_params, SAVE_PLOT_PAPER_PATH,
                                    bin_width_deg=45.0, min_expected_detections=5.0,
                                    log2_odds_cap=3.0, annotate=True):
    """
    Draw the five-panel false-negative analysis and return its numbers.

    (a), (b): TP vs FN speed and half-width. (c), (d): detection odds by signed separation and
    latitude, on one colour scale capped at 2**`log2_odds_cap`. (e): detection odds of overlap
    with another CME, unadjusted and adjusted for (a) to (d), beside the adjusted odds of the
    other factors. `prepared` comes from
    `_fn_analysis_populations`. `annotate=False` drops the
    key, letters, legends and statistics boxes and writes the `_bare` file.

    Returns
    -------
    dict
        `_fn_analysis_summary` plus `bin_width_deg`, `min_expected_detections`,
        `bin_width_sensitivity`, and one `panels` entry per panel.
    """

    _check_bin_width(bin_width_deg)

    populations = prepared['populations']
    colors = {'TP': color_dict['geosphere_lime'], 'FN': color_dict['geosphere_midnight_green']}
    strokes = {'TP': color_dict['geosphere_lime_shade'], 'FN': None}
    figsize = (13, 18)
    font_params = _fonts_for_width(font_params, figsize[0])

    separation_edges, latitude_edges = _detection_bin_edges(bin_width_deg)

    separation_bins = binned_detection_odds(populations, 'phiSigned', separation_edges,
                                            min_expected_detections)
    latitude_bins = binned_detection_odds(populations, 'latitude', latitude_edges,
                                          min_expected_detections)

    spread = [abs(np.log2(b['oddsRatioPlot'])) for b in separation_bins + latitude_bins
              if not b['sparse']]
    limit = min(float(np.ceil(max(spread))), float(log2_odds_cap)) if spread else 1.0
    cmap = detection_odds_colormap(color_dict)
    norm = plt.Normalize(vmin=-limit, vmax=limit)

    fig = plt.figure(figsize=figsize)
    grid = GridSpec(3, 4, figure=fig, height_ratios=[1.0, 1.25, 1.0], hspace=0.55,
                    wspace=0.65, top=0.87)
    axes = [fig.add_subplot(grid[0, 0:2]), fig.add_subplot(grid[0, 2:4]),
            fig.add_subplot(grid[1, 0:2], projection='polar'),
            fig.add_subplot(grid[1, 2:4], projection='polar'),
            fig.add_subplot(grid[2, 0:4])]

    summary = _fn_analysis_summary(prepared)
    summary['bin_width_deg'] = float(bin_width_deg)
    summary['min_expected_detections'] = float(min_expected_detections)

    bootstrap_rng = np.random.default_rng(0)

    panels = [('speed', 'CME speed at 21.5 R$_\\odot$ [km s$^{-1}$]', ' km s$^{-1}$', True),
              ('halfAngle', 'CME half-width [deg]', '°', False)]

    for ax, (key, xlabel, unit, clip_display) in zip(axes[:2], panels):
        summary['panels'][key] = _plot_kde_panel(ax, populations, colors, strokes, key, xlabel,
                                                 unit, clip_display, font_params, bootstrap_rng,
                                                 annotate)

    axes[1].set_ylabel('')

    plot_separation_polar_panel(axes[2], separation_bins, cmap, norm, color_dict, font_params)
    plot_latitude_polar_panel(axes[3], latitude_bins, cmap, norm, color_dict, font_params)

    for key, panel_bins in (('phiSigned', separation_bins), ('latitude', latitude_bins)):
        chi2, p_value, dof = detection_homogeneity_test(panel_bins)
        summary['panels'][key] = {'bin_width_deg': float(bin_width_deg), 'chi2': chi2, 'dof': dof,
                                  'p': p_value, 'bins': panel_bins}

    summary['bin_width_sensitivity'] = detection_bin_width_sensitivity(
        populations, widths=tuple(sorted({*DETECTION_BIN_WIDTHS, float(bin_width_deg)})),
        min_expected_detections=min_expected_detections)

    scalar_map = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    scalar_map.set_array([])
    cbar = fig.colorbar(scalar_map, cax=axes[3].inset_axes([1.06, 0.15, 0.035, 0.70]),
                        orientation='vertical')
    powers = np.arange(-np.floor(limit), np.floor(limit) + 1)
    cbar.set_ticks(powers)
    cbar.set_ticklabels(['1' if p == 0 else (f'{2 ** int(p):g}' if p > 0 else f'1/{2 ** int(-p):g}')
                         for p in powers])
    cbar.set_label('Detection Odds Ratio', fontsize=font_params['label_fontsize'])
    cbar.ax.tick_params(labelsize=font_params['ticks_fontsize'])

    summary['panels']['overlap'] = _plot_overlap_panel(axes[4], prepared, separation_bins,
                                                       color_dict, font_params, annotate)

    if annotate:
        _population_legend(fig, populations, colors, strokes, font_params)
        _place_panel_letters(fig, list(zip(axes, 'abcde')), font_params)

    name = 'strudl_fn_analysis_v2' if annotate else 'strudl_fn_analysis_v2_bare'
    plt.savefig(SAVE_PLOT_PAPER_PATH + name + '.pdf', bbox_inches='tight')
    plt.savefig(SAVE_PLOT_PAPER_PATH + name + '.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    return summary


def make_strudl_overlap_strata_plot(prepared, color_dict, font_params, SAVE_PLOT_PAPER_PATH,
                                    annotate=True):
    """
    Draw the detection rate of overlapping and non-overlapping CMEs within terciles of each
    quantity of the false-negative analysis, with the Mantel-Haenszel odds ratio over them.

    `annotate=False` drops the key, letters and statistics and writes the `_bare` file.

    Returns
    -------
    dict
        Per quantity, the tercile edges, the detection counts per tercile and overlap group, and
        the Mantel-Haenszel `odds_ratio`, interval and `p`.
    """

    visible = prepared['visible']
    detected = visible['associatedStrudlID'].notna().to_numpy()
    overlapping = visible['overlapping'].astype(bool).to_numpy()
    figsize = (13, 10)
    font_params = _fonts_for_width(font_params, figsize[0])
    color = color_dict['geosphere_midnight_green']
    quantities = (('speed', 'CME speed at 21.5 R$_\\odot$ [km s$^{-1}$]'),
                  ('halfAngle', 'CME half-width [deg]'), ('absLatitude', 'CME |latitude| [deg]'),
                  ('phiSigned', 'CME–STEREO-A separation $\\phi$ [deg]'))

    fig, axes = plt.subplots(2, 2, figsize=figsize, sharey=True)
    axes = axes.ravel()
    fig.subplots_adjust(left=0.08, right=0.99, wspace=0.15, hspace=0.5, top=0.89)
    summary = {}

    for ax, (key, xlabel) in zip(axes, quantities):
        tercile, edges = pd.qcut(visible[key].astype(float), 3, labels=False, retbins=True,
                                 duplicates='drop')
        tercile = tercile.to_numpy()
        counts = {}
        tables = []
        for i in range(len(edges) - 1):
            in_bin = tercile == i
            table = [[int((detected & overlapping & in_bin).sum()),
                      int((~detected & overlapping & in_bin).sum())],
                     [int((detected & ~overlapping & in_bin).sum()),
                      int((~detected & ~overlapping & in_bin).sum())]]
            tables.append(table)
            counts[i] = table
            for row, (offset, face) in enumerate(((-0.1, color), (0.1, 'white'))):
                n_detected, n_missed = table[row]
                low, high = proportion_confint(n_detected, n_detected + n_missed, method='wilson')
                rate = n_detected / (n_detected + n_missed)
                ax.errorbar(i + offset, 100 * rate, yerr=[[100 * (rate - low)], [100 * (high - rate)]],
                            fmt='o', ms=12, color=color, markerfacecolor=face, markeredgewidth=1.5,
                            capsize=3)

        stratified = StratifiedTable(tables)
        low, high = stratified.oddsratio_pooled_confint()
        summary[key] = {'edges': [float(e) for e in edges], 'tables': counts,
                        'odds_ratio': float(stratified.oddsratio_pooled),
                        'odds_ratio_ci_low': float(low), 'odds_ratio_ci_high': float(high),
                        'p': float(stratified.test_null_odds().pvalue)}

        ax.set_xticks(range(len(edges) - 1))
        ax.set_xticklabels([f'{edges[i]:.0f}\u2013{edges[i + 1]:.0f}' for i in range(len(edges) - 1)],
                           fontsize=font_params['ticks_fontsize'])
        ax.set_xlim(-0.5, len(edges) - 1.5)
        ax.set_xlabel(xlabel, fontsize=font_params['label_fontsize'])
        ax.tick_params(labelsize=font_params['ticks_fontsize'])
        ax.spines[['top', 'right']].set_visible(False)

    for ax in axes[::2]:
        ax.set_ylabel('Detected [%]', fontsize=font_params['label_fontsize'])
    axes[0].set_ylim(0, None)

    if annotate:
        handles = [Line2D([], [], marker='o', ls='', ms=12, color=color, markerfacecolor=face,
                          markeredgewidth=1.5, label=label)
                   for face, label in ((color, 'Overlapping'), ('white', 'Not overlapping'))]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=2,
                   frameon=False, fontsize=font_params['legend_fontsize'])
        _place_panel_letters(fig, list(zip(axes, 'abcd')), font_params)

    name = 'strudl_fn_overlap_strata' if annotate else 'strudl_fn_overlap_strata_bare'
    plt.savefig(SAVE_PLOT_PAPER_PATH + name + '.pdf', bbox_inches='tight')
    plt.savefig(SAVE_PLOT_PAPER_PATH + name + '.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    return summary


def _read_paired_tracks(paired_tracks_path):
    """
    Read the paired tracks that have a STRUDL counterpart.

    `strudlTrackAvailable` marks the tracks surviving the ecliptic-correction and
    Earth-position-angle cuts in `build_paired_track_records`.
    """

    paired_df = pd.read_json(paired_tracks_path)

    return paired_df[paired_df['strudlTrackAvailable'].astype(bool)]


def _paired_track_overlap(row):
    """
    Interpolate one track's manual elongations onto the STRUDL timestamps they share.

    Restricted to the shared time range because `np.interp` extends the manual profile flat
    outside its range, and most STRUDL tracks start before the first manual point.

    Returns (interpolated manual, STRUDL) elongation arrays.
    """

    time_manual = pd.to_datetime(pd.Series(row['time_manual'])).to_numpy()
    time_strudl = pd.to_datetime(pd.Series(row['time_strudl'])).to_numpy()
    elongation_manual = np.asarray(row['elongation_manual'], dtype=float)
    elongation_strudl = np.asarray(row['elongation_strudl'], dtype=float)

    shared = ((time_strudl >= max(time_manual.min(), time_strudl.min()))
              & (time_strudl <= min(time_manual.max(), time_strudl.max())))

    # date2num because np.interp cannot interpolate over a datetime64 abscissa
    manual_interp = np.interp(mdates.date2num(time_strudl[shared]),
                              mdates.date2num(time_manual), elongation_manual)

    return manual_interp, elongation_strudl[shared]


def _paired_track_profiles(paired_tracks_path):
    """
    Pool the paired tracks into matched points and per-event elongation spans.

    Spans cover each whole track, not just the shared window.

    Returns
    -------
    tuple
        (manual, strudl, spans, n_events). `spans` has one row per event:
        (manual min, manual max, strudl min, strudl max).
    """

    manual, strudl, spans = [], [], []

    for _, row in _read_paired_tracks(paired_tracks_path).iterrows():
        manual_shared, strudl_shared = _paired_track_overlap(row)

        manual.append(manual_shared)
        strudl.append(strudl_shared)
        spans.append((np.min(row['elongation_manual']), np.max(row['elongation_manual']),
                      np.min(row['elongation_strudl']), np.max(row['elongation_strudl'])))

    return (np.concatenate(manual), np.concatenate(strudl),
            np.asarray(spans, dtype=float), len(spans))



# stops at 24 deg, the edge of the HI-1A field of view
_RETENTION_GRID = np.arange(5.0, 24.01, 0.25)


def midnight_green_colormap(color_dict):
    """Sequential white-to-midnight-green colormap for the tracking hexbin."""

    return LinearSegmentedColormap.from_list(
        'midnight_green',
        ['#FFFFFF',
         color_dict['geosphere_midnight_green_15'],
         color_dict['geosphere_midnight_green_40'],
         color_dict['geosphere_midnight_green_70'],
         color_dict['geosphere_midnight_green']])


def _tracking_retention(spans, grid):
    """
    Fraction of manual tracks covering each elongation that STRUDL covers too.

    Returns (retention, n_manual), where n_manual is the denominator per elongation.
    """

    manual = (spans[:, None, 0] <= grid) & (spans[:, None, 1] >= grid)
    both = manual & (spans[:, None, 2] <= grid) & (spans[:, None, 3] >= grid)

    with np.errstate(invalid='ignore'):
        return both.sum(0) / manual.sum(0), manual.sum(0)


def _retention_with_band(spans, grid, n_bootstrap=2000, min_tracks=10, seed=0):
    """
    Retention curve with a 95 % bootstrap band, resampled over events rather than points.

    Returns (retention, low, high, n_manual, valid), where `valid` marks elongations with at
    least `min_tracks` manual tracks; `low` and `high` are NaN elsewhere.
    """

    retention, n_manual = _tracking_retention(spans, grid)
    valid = n_manual >= min_tracks

    rng = np.random.default_rng(seed)
    boot = np.array([_tracking_retention(spans[rng.integers(0, len(spans), len(spans))], grid)[0]
                     for _ in range(n_bootstrap)])

    # restricted to `valid`, which also keeps nanpercentile off all-NaN columns
    low, high = np.full(grid.shape, np.nan), np.full(grid.shape, np.nan)
    low[valid], high[valid] = np.nanpercentile(boot[:, valid], [2.5, 97.5], axis=0)

    return retention, low, high, n_manual, valid


_RESIDUAL_BIN_EDGES = np.arange(4, 25, 2)


def _residual_bin_quantiles(manual, residual):
    """
    Point count and 5/25/50/75/95th residual percentiles per `_RESIDUAL_BIN_EDGES` bin of manual
    elongation, as (counts, quantiles); NaN percentiles under 20 points, where the 5th and 95th
    are just the extremes.
    """

    counts, quantiles = [], []
    for low_edge, high_edge in zip(_RESIDUAL_BIN_EDGES[:-1], _RESIDUAL_BIN_EDGES[1:]):
        in_bin = (manual >= low_edge) & (manual < high_edge)
        counts.append(int(in_bin.sum()))
        quantiles.append(np.percentile(residual[in_bin], [5, 25, 50, 75, 95])
                         if in_bin.sum() >= 20 else [np.nan] * 5)

    return counts, np.asarray(quantiles)


def make_strudl_tracking_performance_plot(paired_tracks_path, color_dict, font_params,
                                          SAVE_PLOT_PAPER_PATH):
    """
    Draw how closely STRUDL's time-elongation profiles follow the manual ones.

    (a) Matched-point density about the 1:1 line. (b) Share of tracks STRUDL still follows at
    each elongation. (c) Residual against elongation. Conditioned on a STRUDL track existing;
    the false-negative figure covers how often one exists. `write_tracking_extra_results`
    writes its numbers.
    """

    manual, strudl, spans, _ = _paired_track_profiles(paired_tracks_path)
    grid = _RETENTION_GRID

    figsize = (13, 5.6)
    font_params = _fonts_for_width(font_params, figsize[0])
    base = color_dict['geosphere_midnight_green']
    tint_40 = color_dict['geosphere_midnight_green_40']
    tint_15 = color_dict['geosphere_midnight_green_15']

    fig = plt.figure(figsize=figsize)
    axes = fig.subplots(1, 3)
    # margins set so the saved figure is not cropped, which would enlarge its printed text
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.27, wspace=0.5)

    ax = axes[0]
    hexes = ax.hexbin(manual, strudl, gridsize=40, extent=(0, 26, 0, 26),
                      cmap=midnight_green_colormap(color_dict), norm=LogNorm(), mincnt=1,
                      linewidths=0)
    ax.plot([0, 26], [0, 26], color='0.3', lw=1, ls='--', label='1:1')
    ax.set(xlim=(0, 26), ylim=(0, 26), aspect='equal',
           xticks=np.arange(0, 26, 5), yticks=np.arange(0, 26, 5))
    ax.set_xlabel('$\\epsilon_\\mathrm{Manual}$ [deg]', fontsize=font_params['label_fontsize'])
    ax.set_ylabel('$\\epsilon_\\mathrm{STRUDL}$ [deg]', fontsize=font_params['label_fontsize'])
    colorbar = fig.colorbar(hexes, cax=ax.inset_axes([0.0, -0.36, 1.0, 0.05]),
                            orientation='horizontal')
    colorbar.set_label('Track points', fontsize=font_params['legend_fontsize'])
    colorbar.ax.tick_params(labelsize=font_params['ticks_fontsize'])
    ax.legend(loc='upper left', frameon=False, fontsize=font_params['legend_fontsize'])

    ax = axes[1]
    retention, low, high, _, valid = _retention_with_band(spans, grid)
    ax.fill_between(grid[valid], low[valid] * 100, high[valid] * 100, color=tint_40, lw=0)
    ax.plot(grid[valid], retention[valid] * 100, color=base, lw=2.5)

    for elongation in (10, 15, 20):
        at = np.argmin(np.abs(grid - elongation))
        ax.plot(elongation, retention[at] * 100, 'o', color=base, ms=8)
        ax.annotate(f'{retention[at] * 100:.0f} %', (elongation, retention[at] * 100),
                    textcoords='offset points', xytext=(6, 6), fontsize=font_params['annotation_fontsize'],
                    color=base)

    ax.set(xlim=(5, 24), ylim=(0, 105))
    ax.set_xlabel('$\\epsilon$ [deg]', fontsize=font_params['label_fontsize'])
    ax.set_ylabel('Tracked by STRUDL [%]', fontsize=font_params['label_fontsize'])

    ax = axes[2]
    residual = manual - strudl
    centres = 0.5 * (_RESIDUAL_BIN_EDGES[1:] + _RESIDUAL_BIN_EDGES[:-1])
    _, quantiles = _residual_bin_quantiles(manual, residual)

    ax.axhline(0, color='0.3', lw=1, ls='--')
    ax.fill_between(centres, quantiles[:, 0], quantiles[:, 4], color=tint_15, lw=0,
                    label='5–95 %')
    ax.fill_between(centres, quantiles[:, 1], quantiles[:, 3], color=tint_40, lw=0,
                    label='25–75 %')
    ax.plot(centres, quantiles[:, 2], color=base, lw=2.5, marker='o', ms=7, label='Median')
    ax.set(xlim=(4, 24))
    ax.set_xlabel('$\\epsilon_\\mathrm{Manual}$ [deg]', fontsize=font_params['label_fontsize'])
    ax.set_ylabel('$\\epsilon_\\mathrm{Manual} - \\epsilon_\\mathrm{STRUDL}$ [deg]',
                  fontsize=font_params['label_fontsize'])
    handles, labels = ax.get_legend_handles_labels()
    legend_style = dict(frameon=False, loc='upper center', fontsize=font_params['legend_fontsize'],
                        handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
    # two legends, since one cannot centre a lone entry in its last row
    ax.add_artist(ax.legend(handles[:2], labels[:2], bbox_to_anchor=(0.5, -0.24), ncol=2,
                            **legend_style))
    ax.legend(handles[2:], labels[2:], bbox_to_anchor=(0.5, -0.345), **legend_style)

    for ax, letter in zip(axes, 'abc'):
        ax.text(0.0, 1.01, f'({letter})', transform=ax.transAxes, va='bottom', fontweight='bold',
                fontsize=font_params['heading_fontsize'])
        ax.tick_params(labelsize=font_params['ticks_fontsize'])
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_box_aspect(1)

    plt.savefig(SAVE_PLOT_PAPER_PATH + 'strudl_tracking_profiles.pdf', bbox_inches='tight')
    plt.savefig(SAVE_PLOT_PAPER_PATH + 'strudl_tracking_profiles.png', dpi=300,
                bbox_inches='tight')
    plt.close(fig)


# 'no_fit' is no forecast; any other outcome but 'arrival' is a predicted non-arrival
PREDICTED_ARRIVAL = 'arrival'
NOT_A_FORECAST = 'no_fit'


def _ratio(numerator, denominator):
    """Division that returns NaN on a zero denominator."""

    return float(numerator) / float(denominator) if denominator else np.nan


def contingency_scores(hits, misses, false_alarms, correct_rejections):
    """
    The skill scores of Verbeke et al. (2019, doi:10.1029/2018SW002046), Table 9.

    POD, SR, FAR, bias and CSI ignore correct rejections. Accuracy, POFD and HK depend on them,
    so they only mean anything against the stated population.

    Returns
    -------
    dict
        The cells as 'H', 'M', 'FA', 'CR', their `total`, and POD, SR, FAR, bias, CSI,
        accuracy, POFD and HK, NaN where a denominator is zero.
    """

    pod = _ratio(hits, hits + misses)
    sr = _ratio(hits, hits + false_alarms)
    pofd = _ratio(false_alarms, correct_rejections + false_alarms)

    return {'H': int(hits),
            'M': int(misses),
            'FA': int(false_alarms),
            'CR': int(correct_rejections),
            'total': int(hits + misses + false_alarms + correct_rejections),
            'POD': pod,
            'SR': sr,
            'FAR': np.nan if np.isnan(sr) else 1.0 - sr,
            'bias': _ratio(hits + false_alarms, hits + misses),
            'CSI': _ratio(hits, hits + misses + false_alarms),
            'accuracy': _ratio(hits + correct_rejections,
                               hits + misses + false_alarms + correct_rejections),
            'POFD': pofd,
            'HK': np.nan if (np.isnan(pod) or np.isnan(pofd)) else pod - pofd}


# the VENN_SETS a CME must be in for each model to predict an arrival
GEOMETRY_MODELS = {
    'Ellipse': ('A',),
    'Ellipse + STRUDL': ('A', 'S'),
    'STRUDL': ('S',),
}

GEOMETRY_POPULATION = 'V'
GEOMETRY_OBSERVED = 'I'

# scored to show where the combined model's precision comes from, not as a pipeline to run
GEOMETRY_REFERENCE = 'STRUDL'


def geometry_contingency(population, predicted, observed):
    """Contingency scores of one yes/no arrival predictor over `population` (boolean masks)."""

    return contingency_scores(hits=int((population & predicted & observed).sum()),
                              misses=int((population & ~predicted & observed).sum()),
                              false_alarms=int((population & predicted & ~observed).sum()),
                              correct_rejections=int((population & ~predicted & ~observed).sum()))


def geometry_skill_summary(donki_df):
    """
    Score each GEOMETRY_MODELS predictor of an Earth arrival over the HI-1A-visible CMEs.

    Uses the Venn set masks, so each model's cells are Venn regions by construction.

    Returns
    -------
    dict
        `models` (one `contingency_scores` dict per model), `reference`, and `population` with
        `n_visible`, `n_arrived` and the set totals.
    """

    masks = get_venn_set_masks(donki_df)

    population = masks[GEOMETRY_POPULATION]
    observed = masks[GEOMETRY_OBSERVED]

    models = {}
    for label, keys in GEOMETRY_MODELS.items():
        predicted = masks[keys[0]]
        for key in keys[1:]:
            predicted = predicted & masks[key]

        models[label] = geometry_contingency(population, predicted, observed)

    return {'models': models,
            'reference': GEOMETRY_REFERENCE,
            'population': {'n_visible': int(population.sum()),
                           'n_arrived': int((population & observed).sum()),
                           'set_totals': {key: int(mask.sum()) for key, mask in masks.items()}}}

def forecast_events(results_df):
    """
    Reduce a forecast results table to one verification event per forecast.

    Rejected DBM fits are counted as `not_forecast` rather than scored as predicted
    non-arrivals, which would credit the model for saying nothing.

    Returns
    -------
    tuple
        (events, not_forecast). Each event has both CME ids, `featureCode`, `predicted`,
        `observed`, and `dt_h`, the signed arrival time error in hours (NaN if a time is missing).
    """

    events = []
    not_forecast = 0

    for _, row in results_df.iterrows():
        outcome = row.get('forecast_outcome')

        if outcome is None or outcome == NOT_A_FORECAST:
            not_forecast += 1
            continue

        arrival_time = pd.to_datetime(row.get('arrival_time [UT]'))
        observed_time = pd.to_datetime(row.get('L1_ist_obs [UT]'))

        if pd.notna(arrival_time) and pd.notna(observed_time):
            dt_h = (arrival_time - observed_time).total_seconds() / 3600.0
        else:
            dt_h = np.nan

        events.append({'cmeID_elevo': row['cmeID_elevo'],
                       'cmeID_strudl': row.get('cmeID_strudl'),
                       'featureCode': row.get('featureCode'),
                       'predicted': outcome == PREDICTED_ARRIVAL,
                       'observed': pd.notna(observed_time),
                       'dt_h': dt_h})

    return events, not_forecast


def hit_error_statistics(errors, n_bootstrap=10000, seed=42):
    """
    Hit-only arrival time error metrics (Verbeke et al. 2019) with 95 % intervals.

    ME takes a Student-t interval; MAE and RMSE take a percentile bootstrap. Non-finite errors
    are dropped.

    Returns
    -------
    dict
        `n`, `ME`, `MAE`, `RMSE`, `sd`, `median_abs`, and `ME_ci`, `MAE_ci`, `RMSE_ci`. Only `n`
        and NaN metrics on an empty sample.
    """

    errors = np.asarray([e for e in errors if np.isfinite(e)], dtype=float)
    n = len(errors)

    if n == 0:
        return {'n': 0, 'ME': np.nan, 'MAE': np.nan, 'RMSE': np.nan, 'sd': np.nan}

    me = float(np.mean(errors))
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    sd = float(np.std(errors, ddof=1)) if n > 1 else np.nan

    summary = {'n': n, 'ME': me, 'MAE': mae, 'RMSE': rmse, 'sd': sd,
               'median_abs': float(np.median(np.abs(errors)))}

    if n > 1:
        half_width = student_t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        summary['ME_ci'] = (me - half_width, me + half_width)

        rng = np.random.default_rng(seed)
        draws = rng.choice(errors, size=(n_bootstrap, n), replace=True)
        summary['MAE_ci'] = tuple(np.percentile(np.mean(np.abs(draws), axis=1), [2.5, 97.5]))
        summary['RMSE_ci'] = tuple(np.percentile(np.sqrt(np.mean(draws ** 2, axis=1)), [2.5, 97.5]))

    else:
        summary['ME_ci'] = (np.nan, np.nan)
        summary['MAE_ci'] = (np.nan, np.nan)
        summary['RMSE_ci'] = (np.nan, np.nan)

    return summary


VERIFICATION_COLOR_KEYS = {'STRUDL-ELEvoHI': 'geosphere_lime',
                           'Manual-ELEvoHI': 'geosphere_midnight_green'}

VERIFICATION_MARKERS = {'STRUDL-ELEvoHI': '^', 'Manual-ELEvoHI': 'o'}

# only pale fills need an outline to hold their edge against the page
VERIFICATION_STROKE_KEYS = {'STRUDL-ELEvoHI': 'geosphere_lime_shade'}


# (colour key, marker, filled) per performance diagram model
GEOMETRY_STYLES = {
    'Ellipse': ('geosphere_midnight_green', 'o', True),
    'Ellipse + STRUDL': ('geosphere_lime_midnight_mix', 's', True),
    'STRUDL': ('geosphere_lime', '^', True),
}

# marker edge colour key per model; None means white
GEOMETRY_EDGE_KEYS = {
    'Ellipse': None,
    'Ellipse + STRUDL': None,
    'STRUDL': 'geosphere_lime_shade',
}

# annotation offsets in points, tuned to where the current data put the markers
GEOMETRY_LABEL_OFFSETS = {
    'Ellipse': (14, 8),
    'Ellipse + STRUDL': (14, 8),
    'STRUDL': (14, -18),
}


def make_performance_diagram(summary, color_dict, font_params, SAVE_PLOT_PAPER_PATH,
                             stem='performance_diagram'):
    """
    Draw POD against success ratio, with CSI and frequency-bias contours, one point per model.

    None of these scores depends on correct rejections, which dominate this population.
    `summary` comes from `geometry_skill_summary`.
    """

    grid = np.linspace(0.001, 1.0, 400)
    sr_grid, pod_grid = np.meshgrid(grid, grid)
    csi_grid = 1.0 / (1.0 / sr_grid + 1.0 / pod_grid - 1.0)
    bias_grid = pod_grid / sr_grid

    figsize = (7.5, 7)
    font_params = _fonts_for_width(font_params, figsize[0])
    fig, ax = plt.subplots(figsize=figsize)

    csi_contours = ax.contourf(sr_grid, pod_grid, csi_grid, levels=np.arange(0.0, 1.1, 0.1),
                               cmap='Greys', alpha=0.35)
    bias_lines = ax.contour(sr_grid, pod_grid, bias_grid, levels=[0.25, 0.5, 1.0, 1.5, 2.0, 4.0],
                            colors='0.4', linestyles='--', linewidths=0.8)
    ax.clabel(bias_lines, fmt='%.2g', fontsize=font_params['annotation_fontsize'])

    for label, scores in summary['models'].items():
        color_key, marker, filled = GEOMETRY_STYLES[label]
        color = color_dict[color_key]

        edge_key = GEOMETRY_EDGE_KEYS[label]
        edge = color_dict[edge_key] if edge_key else 'white'

        legend_label = f'{label} (reference)' if label == GEOMETRY_REFERENCE else label

        ax.plot(scores['SR'], scores['POD'], marker=marker, color=color, markersize=12,
                markerfacecolor=color if filled else 'white',
                markeredgecolor=edge,
                markeredgewidth=1.6 if filled else 2.4,
                linestyle='none', label=legend_label, zorder=4)

        ax.annotate(f'CSI {scores["CSI"]:.2f}\nbias {scores["bias"]:.2f}',
                    (scores['SR'], scores['POD']), textcoords='offset points',
                    xytext=GEOMETRY_LABEL_OFFSETS[label],
                    fontsize=font_params['annotation_fontsize'], color='0.2',
                    bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.85),
                    zorder=5)

    colorbar = fig.colorbar(csi_contours, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label('Critical Success Index', fontsize=font_params['label_fontsize'])
    colorbar.ax.tick_params(labelsize=font_params['ticks_fontsize'])

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Success Ratio (1 − FAR)', fontsize=font_params['label_fontsize'])
    ax.set_ylabel('Probability of Detection', fontsize=font_params['label_fontsize'])
    ax.tick_params(labelsize=font_params['ticks_fontsize'])
    ax.legend(fontsize=font_params['legend_fontsize'], loc='upper center',
              bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)

    fig.savefig(f'{SAVE_PLOT_PAPER_PATH}{stem}.pdf', bbox_inches='tight')
    fig.savefig(f'{SAVE_PLOT_PAPER_PATH}{stem}.png', bbox_inches='tight', dpi=300)
    plt.close(fig)


# (column, axis label, plain form) per scatter panel
FORECAST_ERROR_AXES = (('speed', 'Initial CME speed [km s$^{-1}$]', 'initial CME speed'),
                       ('halfwidth', 'CME half-width [deg]', 'CME half-width'))

# squares and diamonds, since circles and triangles already stand for the two forecast arms
TRACK_DIFFERENCE_MEASURES = (
    ('mean_abs_difference', '$|\\Delta\\epsilon|_\\mathrm{mean}$',
     'mean |Manual - STRUDL| elongation over the shared time', 's',
     'geosphere_midnight_green_70'),
    ('end_difference', '$\\Delta\\epsilon_\\mathrm{max}$',
     'Manual - STRUDL maximum elongation', 'D', 'geosphere_midnight_green_40'))



def forecast_error_table(results_df):
    """
    One row per forecast with both a predicted and an observed arrival.

    Returns
    -------
    pandas.DataFrame
        `error` (forecast minus observation, hours), `speed`, `halfwidth`, and
        `error_low`/`error_high` for the ensemble range.
    """

    events, _ = forecast_events(results_df)
    events = pd.DataFrame(events)

    scoreable = events[events['predicted'] & events['observed']
                       & np.isfinite(events['dt_h'])]

    columns = ['cmeID_elevo', 'vinit [km/s]', 'halfwidth [°]',
               'arrival_time [UT]', 'arrival_time_min [UT]', 'arrival_time_max [UT]']
    table = scoreable.merge(results_df[columns], on='cmeID_elevo', how='left')

    table['error'] = table['dt_h']
    table['speed'] = table['vinit [km/s]'].astype(float)
    table['halfwidth'] = table['halfwidth [°]'].astype(float)

    # the observation is one fixed instant per CME, so the ensemble bounds carry over unshifted
    forecast = pd.to_datetime(table['arrival_time [UT]'])
    table['error_low'] = (forecast - pd.to_datetime(table['arrival_time_min [UT]'])
                          ).dt.total_seconds() / 3600.0
    table['error_high'] = (pd.to_datetime(table['arrival_time_max [UT]']) - forecast
                           ).dt.total_seconds() / 3600.0

    return table


def _forecast_error_correlations(table):
    """Spearman's rho of the error against each FORECAST_ERROR_AXES column; NaN under three events."""

    correlations = {}
    for key, _, _ in FORECAST_ERROR_AXES:
        if len(table) < 3:
            correlations[key] = {'rho': np.nan, 'p': np.nan, 'n': len(table)}
            continue

        rho, p_value = spearmanr(table[key], table['error'])
        correlations[key] = {'rho': float(rho), 'p': float(p_value), 'n': len(table)}

    return correlations


def _track_differences(paired_tracks_path):
    """
    How far each usable STRUDL track departs from its manual track.

    Returns
    -------
    pandas.DataFrame
        Indexed by `cmeID_elevo`: `mean_abs_difference` and `max_abs_difference`, the mean and
        maximum |manual - STRUDL| elongation over the time both tracks share (NaN without shared
        time); `end_difference`, the manual minus the STRUDL maximum elongation over the whole
        tracks; and `coverage`, the STRUDL track's elongation range over the manual one's.
    """

    differences = {}
    for _, row in _read_paired_tracks(paired_tracks_path).iterrows():
        manual_interp, strudl = _paired_track_overlap(row)
        absolute = np.abs(manual_interp - strudl)
        differences[row['cmeID_elevo']] = {
            'mean_abs_difference': absolute.mean() if len(strudl) else np.nan,
            'max_abs_difference': absolute.max() if len(strudl) else np.nan,
            'end_difference': np.max(row['elongation_manual']) - np.max(row['elongation_strudl']),
            'coverage': np.ptp(row['elongation_strudl']) / np.ptp(row['elongation_manual'])}

    return pd.DataFrame.from_dict(differences, orient='index')


def _forecast_track_difference(tables, paired, differences):
    """
    Relate the absolute error difference (|manual| minus |automatic|) to the track differences.

    Negative means the manual forecast is more accurate.

    Returns
    -------
    dict
        `data`, one row per paired CME with a usable STRUDL track: `abs_error_difference` and the
        `TRACK_DIFFERENCE_MEASURES` columns; `n`; and per measure Spearman `rho`, `p` and `n`
        in `correlations`.
    """

    manual, automatic = (tables[label].set_index('cmeID_elevo').loc[paired['cmes'], 'error'].abs()
                         for label in paired['labels'])

    data = differences.join((manual - automatic).rename('abs_error_difference'), how='inner')

    correlations = {}
    for column, *_ in TRACK_DIFFERENCE_MEASURES:
        valid = data[[column, 'abs_error_difference']].dropna()
        rho, p_value = spearmanr(valid[column], valid['abs_error_difference'])
        correlations[column] = {'rho': float(rho), 'p': float(p_value), 'n': len(valid)}

    return {'data': data, 'n': len(data), 'correlations': correlations}


def _arm_error_statistics(table):
    """
    `n`, `hit_error_statistics` as `errors`, and the mean `ensemble_range` in hours.

    The ensemble range is a deterministic sweep over the DBM wind grid, not a prediction
    interval.
    """

    return {'n': int(len(table)),
            'errors': hit_error_statistics(table['error'].to_numpy(float)),
            'ensemble_range': float((table['error_low'] + table['error_high']).mean())}


def _forecast_error_paired(tables, labels):
    """
    Compare the two arms on the CMEs both forecast.

    The arms cover different CMEs, so only the shared events isolate the cost of automatic
    tracking. Paired by CME, hence Wilcoxon signed-rank. Differences are automatic minus manual,
    `labels` being (manual, automatic).

    Returns
    -------
    dict
        {'n': 0} with no shared events; otherwise `n`, the shared `cmes`, `labels`, the mean and
        median difference, the Wilcoxon `p`, and `arms` with `_arm_error_statistics` per arm over
        the shared events.
    """

    manual, automatic = (tables[label].set_index('cmeID_elevo')['error'] for label in labels)
    shared = automatic.index.intersection(manual.index)

    if len(shared) == 0:
        return {'n': 0}

    difference = (automatic[shared] - manual[shared]).to_numpy(float)

    paired = {'n': int(len(shared)),
              'cmes': list(shared),
              'labels': list(labels),
              'mean_difference': float(np.mean(difference)),
              'median_difference': float(np.median(difference)),
              'arms': {label: _arm_error_statistics(
                           tables[label][tables[label]['cmeID_elevo'].isin(shared)])
                       for label in labels}}

    paired['p'] = float(wilcoxon(difference).pvalue) if len(difference) > 1 else np.nan

    return paired


def forecast_error_summary(tables, labels, track_differences):
    """
    Arrival time error numbers for both arms.

    Returns `labels`; `tables`; `arms`, per arm `_arm_error_statistics` with `correlations`;
    `paired`, from `_forecast_error_paired`; and `track_difference`, from
    `_forecast_track_difference`.
    """

    summary = {'arms': {}, 'labels': list(labels), 'tables': tables}

    for label, table in tables.items():
        summary['arms'][label] = {
            **_arm_error_statistics(table),
            'correlations': _forecast_error_correlations(table)}

    summary['paired'] = _forecast_error_paired(tables, labels)
    summary['track_difference'] = _forecast_track_difference(tables, summary['paired'],
                                                             track_differences)

    return summary


def _forecast_error_scatter_panel(ax, tables, colors, strokes, key, xlabel, font_params):
    """Draw both arms' errors against `key`, with ensemble ranges."""

    for label, table in tables.items():
        ax.errorbar(table[key], table['error'],
                    yerr=[table['error_low'], table['error_high']],
                    fmt='none', ecolor=strokes[label] or colors[label], elinewidth=0.9, alpha=0.45,
                    capsize=2, capthick=0.9, zorder=1)

        ax.scatter(table[key], table['error'], s=50, alpha=0.8, color=colors[label],
                   marker=VERIFICATION_MARKERS[label], edgecolor=strokes[label] or 'white',
                   linewidth=0.6, zorder=2)

    ax.axhline(0, color='0.5', lw=0.8, zorder=0)
    ax.set_xlabel(xlabel, fontsize=font_params['label_fontsize'])
    ax.tick_params(labelsize=font_params['ticks_fontsize'])
    ax.spines[['top', 'right']].set_visible(False)


def _forecast_track_difference_panel(ax, track_difference, color_dict, font_params,
                                     annotate=True):
    """
    Draw both track-difference measures against the absolute error difference, the first on the
    left and the second on the right y-axis, with their key above. Negative differences,
    where the manual forecast is more accurate, are shaded in the manual arm's tint, positive
    ones in the automatic arm's tint.
    """

    data = track_difference['data']
    handles = []
    for axis, (column, label, _, marker, color_key) in zip((ax, ax.twinx()),
                                                          TRACK_DIFFERENCE_MEASURES):
        handles.append(axis.scatter(
            data['abs_error_difference'], data[column], s=70, marker=marker,
            color=color_dict[color_key], edgecolor='white', linewidth=0.6, zorder=2,
            label=label))
        axis.set_ylabel(f'{label} [deg]', fontsize=font_params['label_fontsize'])
        axis.tick_params(labelsize=font_params['ticks_fontsize'])
        axis.spines['top'].set_visible(False)

    left, right = ax.get_xlim()
    ax.axvspan(left, 0, color=color_dict['geosphere_midnight_green_15'], lw=0, zorder=0)
    ax.axvspan(0, right, color=color_dict['geosphere_lime_15'], lw=0, zorder=0)
    ax.set_xlim(left, right)
    ax.axvline(0, color='0.5', ls='--', lw=0.8, zorder=0)
    ax.set_xlabel('$|\\Delta t_\\mathrm{Manual}| - |\\Delta t_\\mathrm{STRUDL}|$ [h]',
                  fontsize=font_params['label_fontsize'])

    if annotate:
        ax.legend(handles=handles, fontsize=font_params['legend_fontsize'], loc='lower left',
                  bbox_to_anchor=(0.0, 1.0 + _LEGEND_ABOVE_Y), ncol=2, frameon=False, markerscale=1.6,
                  handlelength=1.0, handletextpad=0.4, borderpad=0.0, borderaxespad=0.0)


def _forecast_error_paired_panel(ax, tables, paired, colors, strokes, font_params):
    """Draw each shared CME's manual and automatic error as a dumbbell, sorted by the manual one."""

    manual_label, automatic_label = paired['labels']
    manual, automatic = (tables[label].set_index('cmeID_elevo').loc[paired['cmes'], 'error']
                         for label in paired['labels'])

    order = manual.sort_values().index
    rows = np.arange(len(order))

    ax.hlines(rows, np.minimum(manual[order], automatic[order]),
              np.maximum(manual[order], automatic[order]), color='0.6', lw=1.2, zorder=1)

    for label, errors in ((manual_label, manual[order]), (automatic_label, automatic[order])):
        ax.scatter(errors, rows, s=90, color=colors[label], marker=VERIFICATION_MARKERS[label],
                   edgecolor=strokes[label] or 'white', linewidth=0.8, zorder=2)

    ax.axvline(0, color='0.5', lw=0.8, zorder=0)
    ax.set_yticks(rows, labels=[])
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_xlabel('Arrival time error [h]', fontsize=font_params['label_fontsize'])
    ax.set_ylabel('CMEs', fontsize=font_params['label_fontsize'])
    ax.tick_params(labelsize=font_params['ticks_fontsize'])
    ax.spines[['top', 'right']].set_visible(False)


def _arm_legend(fig, tables, colors, strokes, font_params, y=1.0):
    """Add a figure-wide legend naming each forecast arm, its marker and its size."""

    handles = [Line2D([], [], ls='none', marker=VERIFICATION_MARKERS[label], ms=16,
                      color=colors[label], markeredgecolor=strokes[label] or 'white',
                      label=f'{label} (N = {len(table)})')
               for label, table in tables.items()]

    return fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, y), ncol=2,
                      frameon=False, fontsize=font_params['legend_fontsize'])


def make_forecast_error_plot(tables, summary, color_dict, font_params, SAVE_PLOT_PAPER_PATH,
                             stem='forecast_error', annotate=True):
    """
    Draw the four-panel arrival time error figure for the manual and automatic arms.

    (a), (b): error against speed and half-width. (c): the two arms' errors on the CMEs both
    forecast. (d): how far their tracks differ against how far their forecasts differ. `summary`
    comes from `forecast_error_summary`.
    """

    colors = {label: color_dict[VERIFICATION_COLOR_KEYS[label]] for label in tables}
    strokes = {label: color_dict[VERIFICATION_STROKE_KEYS[label]]
                      if label in VERIFICATION_STROKE_KEYS else None
               for label in tables}

    figsize = (13, 12)
    font_params = _fonts_for_width(font_params, figsize[0])
    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.34, top=0.91)
    ax_speed = fig.add_subplot(grid[0, 0])
    ax_halfwidth = fig.add_subplot(grid[0, 1], sharey=ax_speed)
    ax_paired = fig.add_subplot(grid[1, 0])
    ax_tracks = fig.add_subplot(grid[1, 1])

    for ax, (key, xlabel, _) in zip((ax_speed, ax_halfwidth), FORECAST_ERROR_AXES):
        _forecast_error_scatter_panel(ax, tables, colors, strokes, key, xlabel, font_params)

    _forecast_error_paired_panel(ax_paired, tables, summary['paired'], colors, strokes,
                                 font_params)
    _forecast_track_difference_panel(ax_tracks, summary['track_difference'], color_dict,
                                     font_params, annotate=annotate)

    ax_speed.set_ylabel('Arrival time error [h]',
                        fontsize=font_params['label_fontsize'])
    plt.setp(ax_halfwidth.get_yticklabels(), visible=False)

    if annotate:
        _arm_legend(fig, tables, colors, strokes, font_params)
        _place_panel_letters(fig, [(ax_speed, 'a'), (ax_halfwidth, 'b'),
                                   (ax_paired, 'c'), (ax_tracks, 'd')], font_params)

    fig.savefig(f'{SAVE_PLOT_PAPER_PATH}{stem}.pdf', bbox_inches='tight')
    fig.savefig(f'{SAVE_PLOT_PAPER_PATH}{stem}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def make_forecast_error_figure(manual_df, strudl_df, paired_tracks_path, pipeline_label_dict,
                               color_dict, font_params, SAVE_PLOT_PAPER_PATH,
                               stem='forecast_error', annotate=True):
    """
    Build both arms' error tables, draw the error figure and return `forecast_error_summary`.

    `annotate=False` drops the statistics above the panels, the legend and the panel letters and
    writes `<stem>_bare`.
    """

    labels = (pipeline_label_dict['elevohi_corrected_label'],
              pipeline_label_dict['elevohi_uncorrected_label'])

    tables = {labels[0]: forecast_error_table(manual_df),
              labels[1]: forecast_error_table(strudl_df)}

    summary = forecast_error_summary(tables, labels, _track_differences(paired_tracks_path))

    make_forecast_error_plot(tables, summary, color_dict, font_params, SAVE_PLOT_PAPER_PATH,
                             stem=stem if annotate else f'{stem}_bare', annotate=annotate)

    return summary


def load_forecast_results(path):
    """
    Read an ELEvoHI ensemble results file, normalising the observed-arrival column name.

    Raises ValueError if the file predates the `forecast_outcome` field.
    """

    df = pd.read_json(path)

    if 'L1_ist_obs' in df.columns:
        df = df.rename(columns={'L1_ist_obs': 'L1_ist_obs [UT]'})

    if 'forecast_outcome' not in df.columns:
        raise ValueError(f'{path} predates the forecast_outcome field; re-run the forecast')

    return df


ALERT_MODELS = (('Ellipse', 'Ellipse'), ('Ellipse + STRUDL', 'STRUDL + Ellipse'))

ALERT_CELLS = ('H', 'FA', 'M', 'CR')

ALERT_METRICS = (('POD', 'Hit rate (POD)', '1'),
                 ('SR', 'Success ratio (SR)', '1'),
                 ('bias', 'Bias score', '1'),
                 ('CSI', 'Critical success index (CSI)', '1'),
                 ('accuracy', 'Accuracy', '1'),
                 ('POFD', 'False alarm rate (POFD)', '0'),
                 ('HK', r'Hanssen \& Kuipers discriminant (HK)', '1'))


def _latex_table(caption, label, colspec, body):
    """Wrap `body` rows in a booktabs table float."""

    return '\n'.join(['% written by make_paper_plots.py, do not edit by hand',
                      r'% requires \usepackage{booktabs}',
                      r'\begin{table}[htbp]',
                      r'\centering',
                      f'\\caption{{{caption}}}',
                      f'\\label{{{label}}}',
                      f'\\begin{{tabular}}{{{colspec}}}',
                      r'\toprule',
                      *body,
                      r'\bottomrule',
                      r'\end{tabular}',
                      r'\end{table}',
                      ''])


def _row(cells):
    """One LaTeX table row."""

    return ' & '.join(cells) + r' \\'


def write_strudl_detection_table(prepared, save_path):
    """Write strudl_detection_table.txt from `_fn_analysis_populations` output."""

    counts = _fn_analysis_summary(prepared)
    n_tp, n_fp, n_fn = counts['n_tp'], counts['n_fp'], counts['n_fn']
    offset_hours = prepared['populations']['TP']['timeDifferenceMinutes'].abs().mean() / 60.0

    body = [_row(['Metric', 'Result']),
            r'\midrule',
            _row([r'$\Delta t_\mathrm{start}$', f'{offset_hours:.2f} h']),
            _row(['Precision', f'{n_tp / (n_tp + n_fp):.2f}']),
            _row(['Recall', f'{n_tp / (n_tp + n_fn):.2f}']),
            _row(['Total CMEs', f'{n_tp + n_fn}']),
            _row(['True Positives', f'{n_tp}']),
            _row(['False Positives', f'{n_fp}']),
            _row(['False Negatives', f'{n_fn}'])]

    with open(f'{save_path}strudl_detection_table.txt', 'w') as handle:
        handle.write(_latex_table('STRUDL detection performance against the matched DONKI CMEs. '
                                  r'$\Delta t_\mathrm{start}$ is the mean absolute offset between '
                                  'a STRUDL detection and its matched DONKI CME.',
                                  'tab:strudl_detection', 'lr', body))


FN_QUANTITY_LABELS = {'speed': 'speed', 'halfAngle': 'half-width', 'absLatitude': '|latitude|',
                      'latitude': 'latitude', 'phiSigned': 'separation phi'}


def _odds_ratio_text(odds_ratio, low, high, p_value=None):
    text = f'{odds_ratio:.2f} [{low:.2f}, {high:.2f}]'
    return text if p_value is None else f'{text}, p = {_format_p(p_value)}'


def write_fn_extra_results(prepared, fn_summary, strata_summary, save_path):
    """Append the test statistics of `make_strudl_fn_analysis_plot_v2` and `make_strudl_overlap_strata_plot`."""

    width = fn_summary['bin_width_deg']
    overlap = fn_summary['panels']['overlap']
    model = overlap['adjusted']

    explanation = ('DONKI CMEs that could appear in the STEREO-A HI-1 field of view, split into those '
                   'with a matched STRUDL track (TP) and those without (FN), using the raw DONKI '
                   'parameters. Speed and half-width compare TP with FN by the two-sided Mann-Whitney '
                   'U test, with Cliff\'s delta (positive: TP larger) and a 95 % bootstrap interval. '
                   f'The homogeneity tests are chi-squared tests of the detected fraction across the '
                   f'{width:.0f} deg bins of separation and latitude, leaving out bins expecting fewer '
                   'than five detections. Overlap odds ratios compare the detection odds of overlapping '
                   'with non-overlapping CMEs: unadjusted with Fisher\'s exact test, adjusted by a '
                   'logistic regression on overlap, log speed, half-width, |latitude| and the separation '
                   'bins, with likelihood-ratio p-values, Wald intervals, continuous odds ratios per '
                   'interquartile range and separation-bin odds ratios against the average bin. The '
                   'Mantel-Haenszel odds ratios pool the overlap effect over terciles of one quantity '
                   'each. The bin-width scan repeats the homogeneity tests and the adjusted overlap '
                   'odds ratio at each width; the bin odds ratios compare one bin with all other CMEs '
                   '(conditional estimate, exact interval).')

    visible = prepared['visible']
    tp, fn = prepared['populations']['TP'], prepared['populations']['FN']
    half_width = visible['halfAngle']
    metrics = [('TP', fn_summary['n_tp']), ('FN', fn_summary['n_fn']),
               ('FN / TP size ratio', f"{fn_summary['n_fn'] / fn_summary['n_tp']:.1f}"),
               ('Mean speed TP', f"{tp['speed'].mean():.0f} km/s"),
               ('Half-width values that are ties', _percent(1 - half_width.nunique() / len(half_width)))]
    for key, unit in (('speed', ' km/s'), ('halfAngle', ' deg')):
        panel = fn_summary['panels'][key]
        label = FN_QUANTITY_LABELS[key]
        metrics += [(f'Median {label} TP / FN', f"{panel['median_tp']:.0f}{unit} / {panel['median_fn']:.0f}{unit}"),
                    (f"Cliff's delta of {label}", f"{panel['delta']:+.2f} [{panel['delta_ci_low']:+.2f}, "
                                                  f"{panel['delta_ci_high']:+.2f}]"),
                    (f'Mann-Whitney p of {label}', _format_p(panel['p']))]
    for key in ('phiSigned', 'latitude'):
        panel = fn_summary['panels'][key]
        metrics.append((f'Chi-squared homogeneity test of {FN_QUANTITY_LABELS[key]}',
                        f"chi2 = {panel['chi2']:.2f}, dof = {panel['dof']}, p = {_format_p(panel['p'])}"))
    _, p_value = mannwhitneyu(tp['absLatitude'], fn['absLatitude'], alternative='two-sided')
    metrics.append(('Median |latitude| TP / FN, Mann-Whitney p',
                    f"{tp['absLatitude'].median():.0f} deg / {fn['absLatitude'].median():.0f} deg, "
                    f"p = {_format_p(p_value)}"))

    adjusted_by_width = {}
    for separation, latitude in zip(*fn_summary['bin_width_sensitivity'].values()):
        width_deg = separation['bin_width_deg']
        separation_edges, latitude_edges = _detection_bin_edges(width_deg)
        bins = {'phiSigned': binned_detection_odds(prepared['populations'], 'phiSigned', separation_edges),
                'latitude': binned_detection_odds(prepared['populations'], 'latitude', latitude_edges)}
        adjusted_by_width[width_deg] = _detection_model(visible, bins['phiSigned'])
        adjusted = adjusted_by_width[width_deg]
        metrics += [(f'{width_deg:.0f} deg bins: homogeneity p of separation / latitude',
                     f"{_format_p(separation['p'])} / {_format_p(latitude['p'])}"),
                    (f'{width_deg:.0f} deg bins: sparse separation bins / CMEs dropped, latitude CMEs dropped',
                     f"{separation['n_sparse']} / {separation['n_discarded']}, {latitude['n_discarded']}"),
                    (f'{width_deg:.0f} deg bins: adjusted overlap odds ratio, separation p',
                     f"{_odds_ratio_text(adjusted['overlap']['odds_ratio'], adjusted['overlap']['ci_low'], adjusted['overlap']['ci_high'], adjusted['overlap']['p'])}, "
                     f"separation p = {_format_p(adjusted['separation_p'])}")]
        if width_deg in (30.0, 45.0, 60.0):
            metrics += [(f"{width_deg:.0f} deg bins: {FN_QUANTITY_LABELS[key]} {_signed_degrees(b['low'])} to "
                         f"{_signed_degrees(b['high'])} odds ratio (n = {b['nTp'] + b['nFn']})",
                         'sparse' if b['sparse'] else _odds_ratio_text(b['oddsRatio'], b['ciLow'], b['ciHigh']))
                        for key in ('phiSigned', 'latitude') for b in bins[key]]
    overlapping = visible['overlapping'].astype(bool)
    detected = visible['associatedStrudlID'].notna()
    metrics += [('Detection rate overlapping / not overlapping',
                 f'{detected[overlapping].mean() * 100:.1f} % / {detected[~overlapping].mean() * 100:.1f} %'),
                ('Median half-width overlapping / not overlapping',
                 f"{half_width[overlapping].median():.0f} deg / {half_width[~overlapping].median():.0f} deg"),
                ('Overlapping TP / FN', f"{overlap['tp_overlapping']} / {overlap['fn_overlapping']}"),
                ('Not overlapping TP / FN', f"{overlap['tp_not_overlapping']} / {overlap['fn_not_overlapping']}"),
                ('Unadjusted overlap odds ratio', _odds_ratio_text(overlap['odds_ratio'], overlap['odds_ratio_ci_low'],
                                                                   overlap['odds_ratio_ci_high'], overlap['p'])),
                ('Logistic model CMEs / detected', f"{model['n']} / {model['n_detected']}"),
                ('Detections per model parameter', f"{model['n_detected'] / model['n_parameters']:.0f}"),
                ('Adjusted overlap odds ratio', _odds_ratio_text(model['overlap']['odds_ratio'], model['overlap']['ci_low'],
                                                                 model['overlap']['ci_high'], model['overlap']['p']))]
    metrics += [(f'Adjusted odds ratio of {label.lower()}, per IQR',
                 _odds_ratio_text(c['odds_ratio'], c['ci_low'], c['ci_high'], c['p']))
                for term, label in _DETECTION_MODEL_COVARIATES for c in [model['covariates'][term]]]
    quartiles = {term: model['covariates'][term]['quartiles'] for term, _ in _DETECTION_MODEL_COVARIATES}
    metrics.append(('Model IQRs: speed, half-width, |latitude|',
                    f"{np.exp(quartiles['log_speed'][0]):.0f} to {np.exp(quartiles['log_speed'][1]):.0f} km/s, "
                    f"{quartiles['half_width'][0]:.0f} to {quartiles['half_width'][1]:.0f} deg, "
                    f"{quartiles['abs_latitude'][0]:.0f} to {quartiles['abs_latitude'][1]:.0f} deg"))
    metrics.append(('Separation likelihood-ratio p', _format_p(model['separation_p'])))
    metrics += [(f"Separation bin {_signed_degrees(b['low'])} to {_signed_degrees(b['high'])} odds ratio",
                 _odds_ratio_text(b['odds_ratio'], b['ci_low'], b['ci_high'])) for b in model['separation']]
    metrics.append(('Adjusted overlap odds ratio, spline speed and half-width',
                    _odds_ratio_text(model['overlap_spline']['odds_ratio'], model['overlap_spline']['ci_low'],
                                     model['overlap_spline']['ci_high'])))
    metrics += [(f"Mantel-Haenszel overlap odds ratio over {FN_QUANTITY_LABELS[key]} terciles "
                 f"({'-'.join(f'{edge:.0f}' for edge in s['edges'])})",
                 _odds_ratio_text(s['odds_ratio'], s['odds_ratio_ci_low'], s['odds_ratio_ci_high'], s['p']))
                for key, s in strata_summary.items()]

    lower = [(key, tercile) for key, s in strata_summary.items() for tercile, table in s['tables'].items()
             if table[0][0] / sum(table[0]) < table[1][0] / sum(table[1])]
    exceptions = [f'{FN_QUANTITY_LABELS[key]} tercile {tercile + 1}' for key, s in strata_summary.items()
                  for tercile in s['tables'] if (key, tercile) not in lower]
    metrics.append(('Strata where overlapping CMEs are detected less often',
                    f"{len(lower)} of {len(lower) + len(exceptions)}"
                    + (f" (exceptions: {', '.join(exceptions)})" if exceptions else '')))

    estimates = ([overlap['odds_ratio'], model['overlap_spline']['odds_ratio']]
                 + [adjusted['overlap']['odds_ratio'] for adjusted in adjusted_by_width.values()]
                 + [s['odds_ratio'] for s in strata_summary.values()])
    metrics.append(('Range of the overlap odds ratio over all specifications',
                    f'{min(estimates):.2f} to {max(estimates):.2f}'))

    append_extra_results(save_path, 'STRUDL false negatives', explanation, metrics)


def write_alert_table(summary, save_path):
    """Write alert_table.txt from `geometry_skill_summary` output, without the reference model."""

    models = [summary['models'][key] for key, _ in ALERT_MODELS]

    body = [_row([''] + ['Perfect'] + [title for _, title in ALERT_MODELS]),
            r'\midrule']
    body += [_row([cell, '--'] + [f'{scores[cell]}' for scores in models])
             for cell in ALERT_CELLS]
    body.append(r'\midrule')
    body += [_row([title, perfect] + [f'{scores[key]:.3f}' for scores in models])
             for key, title, perfect in ALERT_METRICS]

    with open(f'{save_path}alert_table.txt', 'w') as handle:
        handle.write(_latex_table('Contingency table and skill scores for an Earth-arrival alert, '
                                  f"over the {summary['population']['n_visible']} CMEs that could "
                                  'appear in the HI-1A field of view.',
                                  'tab:alert', 'lrrr', body))


def write_alert_extra_results(summary, save_path):
    """Append the alert population and the reference model, which alert_table.txt leaves out."""

    population = summary['population']
    reference = summary['models'][summary['reference']]

    explanation = ('Earth-arrival alert of the performance diagram, scored over the DONKI CMEs that '
                   'could appear in the STEREO-A HI-1 field of view. An arrival is a DONKI IPS at '
                   'Earth linked to the CME. Arrivals outside the population are CMEs with a linked '
                   'Earth IPS that could not appear in HI-1A, so no model here can forecast them. '
                   f'The {summary["reference"]} reference predicts an arrival for every CME with a '
                   'STRUDL match; it is plotted, but left out of alert_table.txt. POD and SR '
                   'intervals are 95 % Wilson score intervals. The Fisher tests ask whether STRUDL '
                   'detection is linked to arrival, among the CMEs Ellipse flags (Ellipse + STRUDL '
                   'is a subset of Ellipse) and across the whole population.')

    metrics = [('CMEs that could appear in HI-1A', population['n_visible']),
               ('Earth arrivals among them', population['n_arrived']),
               ('Earth arrivals outside the population',
                population['set_totals'][GEOMETRY_OBSERVED] - population['n_arrived']),
               *[(f"{summary['reference']} {cell}", reference[cell]) for cell in ('H', 'M', 'FA', 'CR')],
               ('CMEs without an arrival', _percent(1 - population['n_arrived'] / population['n_visible'])),
               *[(f"{summary['reference']} {score}", f'{reference[score]:.3f}')
                 for score in ('POD', 'SR', 'CSI', 'bias', 'accuracy', 'POFD', 'HK')]]

    for label, scores in summary['models'].items():
        for score, successes, trials in (('POD', scores['H'], scores['H'] + scores['M']),
                                         ('SR', scores['H'], scores['H'] + scores['FA'])):
            low, high = proportion_confint(successes, trials, method='wilson')
            metrics.append((f'{label} {score} [95 % CI]', f'{scores[score]:.2f} [{low:.2f}, {high:.2f}]'))
        metrics += [(f'{label} FAR', f"{scores['FAR']:.2f}"),
                    (f'{label} CR share of all cells', _percent(scores['CR'] / scores['total']))]

    ellipse, combined = summary['models']['Ellipse'], summary['models']['Ellipse + STRUDL']
    metrics += [('Ellipse hits removed by requiring STRUDL', f"{ellipse['H'] - combined['H']} of {ellipse['H']}"),
                ('Ellipse false alarms removed by requiring STRUDL',
                 f"{ellipse['FA'] - combined['FA']} of {ellipse['FA']}")]

    for name, table in (('among Ellipse alerts', [[combined['H'], ellipse['H'] - combined['H']],
                                                  [combined['FA'], ellipse['FA'] - combined['FA']]]),
                        ('across the population', [[reference['H'], reference['M']],
                                                   [reference['FA'], reference['CR']]])):
        odds_ratio, p_value = fisher_exact(table)
        detected_arrivals = table[0][0] / sum(table[0])
        detected_non_arrivals = table[1][0] / sum(table[1])
        metrics.append((f'STRUDL detection of arrivals against non-arrivals {name}',
                        f'{detected_arrivals * 100:.0f} % against {detected_non_arrivals * 100:.0f} %, '
                        f'Fisher OR {odds_ratio:.1f}, p = {_format_p(p_value)}'))

    append_extra_results(save_path, 'Earth-arrival alert', explanation, metrics)


def _error_with_ci(errors, key):
    """One MAE or ME table cell with its confidence interval."""

    low, high = errors[f'{key}_ci']

    return f'${errors[key]:.1f}\\,[{low:.1f},\\,{high:.1f}]$'


def _forecast_table_section(title, arms, labels):
    """One titled section of the forecast table."""

    stats = [arms[label] for label in labels]

    return [_row([f'\\multicolumn{{3}}{{l}}{{\\textit{{{title}}}}}']),
            _row(['$N$'] + [f"{arm['n']}" for arm in stats]),
            _row(['MAE (h)'] + [_error_with_ci(arm['errors'], 'MAE') for arm in stats]),
            _row(['ME (h)'] + [_error_with_ci(arm['errors'], 'ME') for arm in stats]),
            _row(['Ensemble range (h)'] + [f"{arm['ensemble_range']:.1f}" for arm in stats])]


def write_forecast_table(summary, save_path):
    """Write forecast_table.txt from `forecast_error_summary` output."""

    labels = summary['labels']

    body = [_row([''] + labels), r'\midrule']
    body += _forecast_table_section('All valid predictions', summary['arms'], labels)
    body.append(r'\midrule')
    body += _forecast_table_section('Common events', summary['paired']['arms'], labels)

    with open(f'{save_path}forecast_table.txt', 'w') as handle:
        handle.write(_latex_table('Arrival-time forecast errors, with 95 per cent confidence '
                                  'intervals in brackets. The ensemble range is the mean width of '
                                  'the DBM wind sweep, a deterministic range rather than a '
                                  'prediction interval.',
                                  'tab:forecast', 'lrr', body))


def write_forecast_extra_results(summary, save_path):
    """Append the correlation, paired and track-difference numbers of the forecast error figure."""

    labels = summary['labels']
    paired = summary['paired']
    track_difference = summary['track_difference']

    explanation = ('Arrival time errors (predicted minus in situ) of the forecasts with both a '
                   'predicted and an observed arrival. Spearman rho relates each arm\'s error to '
                   'the CME parameters of panels (a) and (b). Common events are the CMEs both arms '
                   f'forecast; differences are {labels[1]} minus {labels[0]}, tested with the '
                   'Wilcoxon signed-rank test. The absolute error difference is the absolute '
                   f'arrival time error of {labels[0]} minus that of {labels[1]} on the common '
                   'events (negative: Manual more accurate), related by '
                   'Spearman rho to the mean |Manual - STRUDL| elongation over the time both tracks '
                   'share and to the Manual minus the STRUDL maximum elongation.')

    metrics = [(f'{label}: Spearman rho of the error with {plain}',
                f"{correlation['rho']:+.2f}, p = {_format_p(correlation['p'])} "
                f"(n = {correlation['n']})")
               for label in labels for key, _, plain in FORECAST_ERROR_AXES
               for correlation in [summary['arms'][label]['correlations'][key]]]
    metrics += [('Common events', paired['n']),
                ('Median difference', f"{paired['median_difference']:+.1f} h"),
                ('Mean difference', f"{paired['mean_difference']:+.1f} h"),
                ('Wilcoxon signed-rank p', _format_p(paired['p']))]
    metrics += [(f'{label} MAE on common events', f"{paired['arms'][label]['errors']['MAE']:.1f} h")
                for label in labels]
    metrics += [(f'Spearman rho of the absolute error difference with the {plain}',
                 f"{correlation['rho']:+.2f}, p = {_format_p(correlation['p'])} "
                 f"(n = {correlation['n']})")
                for column, _, plain, *_ in TRACK_DIFFERENCE_MEASURES
                for correlation in [track_difference['correlations'][column]]]
    metrics += _forecast_detail_metrics(summary)

    append_extra_results(save_path, 'Arrival time error', explanation, metrics)


def _rho_text(x, y):
    rho, p_value = spearmanr(x, y, nan_policy='omit')
    return f'{rho:+.2f}, p = {_format_p(p_value)}'


def _partial_spearman(x, y, z):
    """Spearman rho of `x` with `y` with `z` partialled out linearly on ranks, with its t-test p."""

    ranks = [rankdata(values) for values in (x, y, z)]

    def residual(values):
        return values - np.polyval(np.polyfit(ranks[2], values, 1), ranks[2])

    rho = np.corrcoef(residual(ranks[0]), residual(ranks[1]))[0, 1]
    dof = len(ranks[2]) - 3
    p_value = 2 * student_t.sf(abs(rho) * np.sqrt(dof / (1 - rho ** 2)), dof)
    return rho, p_value


def _forecast_detail_metrics(summary):
    """
    The forecast error numbers behind the stats file's text: the speed and half-width coupling,
    the per-CME comparison of the arms, and the robustness checks of panels (c) and (d).
    """

    labels = summary['labels']
    manual_label, automatic_label = labels
    tables = {label: summary['tables'][label].set_index('cmeID_elevo') for label in labels}
    cmes = summary['paired']['cmes']
    manual, automatic = (tables[label].loc[cmes] for label in labels)
    manual_error, automatic_error = manual['error'], automatic['error']

    metrics = [(f'{label}: largest arrival time error', f"{table['error'].max():+.1f} h") for label, table in tables.items()]
    for label, table in tables.items():
        rho, p_value = spearmanr(table['speed'], table['halfwidth'])
        metrics.append((f'{label}: Spearman rho of speed with half-width', f'{rho:+.2f}, p = {_format_p(p_value)}'))
        for name, (x, z) in (('speed given half-width', ('speed', 'halfwidth')),
                             ('half-width given speed', ('halfwidth', 'speed'))):
            rho, p_value = _partial_spearman(table[x], table['error'], table[z])
            metrics.append((f'{label}: partial Spearman rho of the error with {name}',
                            f'{rho:+.2f}, p = {_format_p(p_value)}'))

    metrics += [('Common events with identical half-width in both arms',
                 f"{int((manual['halfwidth'] == automatic['halfwidth']).sum())} of {len(cmes)}"),
                ('Common events with identical initial speed in both arms',
                 f"{int((manual['speed'] == automatic['speed']).sum())} of {len(cmes)}"),
                (f'Common events where {automatic_label} is less accurate',
                 f'{int((automatic_error.abs() > manual_error.abs()).sum())} of {len(cmes)}'),
                (f'Common events where {automatic_label} forecasts later',
                 f'{int((automatic_error > manual_error).sum())} of {len(cmes)}'),
                ('Common events where both arms miss by at most 20 h',
                 f'{int(((manual_error.abs() <= 20) & (automatic_error.abs() <= 20)).sum())} of {len(cmes)}'),
                *[(f'{label} misses of more than 30 h on common events', int((error.abs() > 30).sum()))
                  for label, error in ((manual_label, manual_error), (automatic_label, automatic_error))],
                (f'Largest {manual_label} miss on common events', f'{manual_error.abs().max():.1f} h')]

    absolute_difference = automatic_error.abs() - manual_error.abs()
    metrics.append((f'Median absolute error difference, {automatic_label} minus {manual_label}',
                    f'{absolute_difference.median():+.1f} h, Wilcoxon p = {_format_p(wilcoxon(absolute_difference).pvalue)}'))

    difference = automatic_error - manual_error
    largest = difference.idxmax()
    rest = difference.drop(largest)
    metrics += [('Largest signed difference', f'{difference[largest]:+.1f} h ({automatic_label} error '
                                              f'{automatic_error[largest]:+.1f} h)'),
                ('Without it: median difference and Wilcoxon p',
                 f'{rest.median():+.1f} h, p = {_format_p(wilcoxon(rest).pvalue)}')]

    data = summary['track_difference']['data']
    response = data['abs_error_difference']
    mean_difference = data['mean_abs_difference'].dropna()
    end_difference = data['end_difference']
    metrics += [('Mean absolute error difference |Manual| - |STRUDL|', f'{response.mean():+.1f} h'),
                ('Common events where Manual / STRUDL is more accurate',
                 f'{int((response < 0).sum())} / {int((response > 0).sum())}'),
                ('Mean |Manual - STRUDL| elongation, median (range)',
                 f'{mean_difference.median():.2f} deg ({mean_difference.min():.2f} to {mean_difference.max():.1f})'),
                ('Events with a mean |Manual - STRUDL| elongation above 3 deg', int((mean_difference > 3).sum())),
                ('Events with a mean |Manual - STRUDL| elongation below 1 deg and |error difference| <= 10 h',
                 int(((data['mean_abs_difference'] < 1) & (response.abs() <= 10)).sum())),
                ('Manual - STRUDL maximum elongation, median (range)',
                 f'{end_difference.median():+.1f} deg ({end_difference.min():+.1f} to {end_difference.max():+.1f})'),
                ('Events where STRUDL stops earlier', f'{int((end_difference > 0).sum())} of {len(end_difference)}')]

    for n_dropped, name in ((1, 'largest accuracy loss'), (2, 'two largest accuracy losses')):
        dropped = response.nsmallest(n_dropped).index
        rest = data.drop(dropped)
        losses = ', '.join(f'{response[cme]:+.1f} h' for cme in dropped)
        metrics += [(f'Without the {name} ({losses}): Spearman rho with the {plain}',
                     _rho_text(rest[column], rest['abs_error_difference']))
                    for column, _, plain, *_ in TRACK_DIFFERENCE_MEASURES]

    shift = (manual_error - automatic_error).reindex(data.index)
    metrics += [('Spearman rho of the absolute error difference with the maximum |Manual - STRUDL| elongation',
                 _rho_text(data['max_abs_difference'], response)),
                ('Spearman rho of the absolute error difference with the STRUDL coverage of the manual range',
                 _rho_text(data['coverage'], response)),
                *[(f'Spearman rho of the signed shift t_Manual - t_STRUDL with the {plain}', _rho_text(data[column], shift))
                  for column, _, plain, *_ in TRACK_DIFFERENCE_MEASURES]]

    return metrics


def append_extra_results(save_path, title, explanation, metrics):
    """Append one section of `name: value` lines to extra_results.txt, for numbers quoted in the text."""

    with open(f'{save_path}extra_results.txt', 'a') as handle:
        handle.write('\n'.join([title, explanation, '', *[f'{name}: {value}' for name, value in metrics], '', '']))


def write_helcats_extra_results(statistics_path, save_path):
    """Append the STRUDL-vs-HELCATS detection statistics from `get_helcats_strudl_statistics`."""

    with open(statistics_path) as handle:
        stats = json.load(handle)

    start, end = (time[:10] for time in stats['timeframe'])

    explanation = (f'STRUDL CMEs matched one-to-one against the HELCATS WP3 (HIGeoCAT) STEREO-A '
                   f'time-elongation tracks from {start} to {end}. A pair matches when the tracks '
                   'overlap in time by at least 25 % and their mean elongation along the HELCATS '
                   'position angle (+-2 deg) differs by at most 4 deg. Total CMEs is the number of '
                   'HELCATS CMEs (TP + FN). True positives are matched pairs, false positives STRUDL '
                   'CMEs without a HELCATS match, false negatives HELCATS CMEs without a STRUDL '
                   'match. Precision = TP / (TP + FP), recall = TP / (TP + FN). The start- and '
                   'end-time differences are the mean absolute differences between the first and '
                   'last frame times of the matched tracks.')

    append_extra_results(save_path, 'STRUDL detection against HELCATS', explanation,
                         [('Total CMEs', stats['totalCmes']),
                          ('True Positives', stats['truePositives']),
                          ('False Positives', stats['falsePositives']),
                          ('False Negatives', stats['falseNegatives']),
                          ('Precision', f"{stats['precision']:.2f}"),
                          ('Recall', f"{stats['recall']:.2f}"),
                          ('Mean start-time difference', f"{stats['meanStartErrorHours']:.2f} h"),
                          ('Mean end-time difference', f"{stats['meanEndErrorHours']:.2f} h")])


_RETENTION_REPORTED = (5, 7.5, 10, 12.5, 15, 17.5, 20, 22, 23, 24)


def _percent(fraction):
    return f'{fraction * 100:.0f} %'


def write_tracking_extra_results(paired_tracks_path, save_path):
    """Append the numbers of `make_strudl_tracking_performance_plot`."""

    paired_df = pd.read_json(paired_tracks_path)
    usable = _read_paired_tracks(paired_tracks_path)
    per_track = [_paired_track_overlap(row) for _, row in usable.iterrows()]
    points_per_track = np.array([len(strudl_shared) for _, strudl_shared in per_track])
    track_medians = np.array([np.median(manual_shared - strudl_shared)
                              for manual_shared, strudl_shared in per_track if len(strudl_shared)])

    manual, strudl, spans, n_events = _paired_track_profiles(paired_tracks_path)
    residual = manual - strudl
    retention, low, high, n_manual, valid = _retention_with_band(spans, _RETENTION_GRID)
    counts, quantiles = _residual_bin_quantiles(manual, residual)

    explanation = ('Hand-corrected (manual) STEREO-A HI-1 time-elongation tracks of DONKI CMEs '
                   'paired with the automatic STRUDL track of the same CME. A STRUDL ID means STRUDL '
                   'detected the CME; a usable STRUDL track also survives the ecliptic-correction and '
                   'Earth-position-angle cuts, and only those tracks enter the figure. Matched points '
                   'are STRUDL time steps within the time range both tracks share, with the manual '
                   'elongation interpolated onto them. Retention is the share of manual tracks '
                   'covering an elongation whose STRUDL track covers it too, with a 95 % bootstrap '
                   'interval over tracks where at least 10 tracks remain; n is the number of manual '
                   'tracks covering that elongation. The residual is Manual minus STRUDL elongation '
                   'over all matched points; the per-track median is the median residual of one track. '
                   'The residual bins are 2 deg bins of manual elongation, given as the point count and '
                   'the 5th / 25th / 50th / 75th / 95th percentiles in deg.')

    metrics = [('Manual tracks', len(paired_df)),
               ('Manual tracks with a STRUDL ID', int(paired_df['cmeID_strudl'].notna().sum())),
               ('Manual tracks with a usable STRUDL track', n_events),
               ('Usable tracks sharing no time with their manual track', int((points_per_track == 0).sum())),
               ('Matched track points', int(manual.size)),
               ('Matched points per track, median (range)',
                f'{np.median(points_per_track):g} ({points_per_track.min()} to {points_per_track.max()})'),
               ('Median residual', f'{np.median(residual):.2f} deg'),
               ('Residual IQR', f"{np.percentile(residual, 25):+.2f} to {np.percentile(residual, 75):+.2f} deg"),
               ('Mean residual', f'{residual.mean():+.2f} deg'),
               ('Mean absolute residual', f'{np.abs(residual).mean():.2f} deg'),
               ('RMS residual', f'{np.sqrt(np.mean(residual ** 2)):.2f} deg'),
               ('Matched points within 0.5 / 1 / 2 deg',
                ' / '.join(_percent(np.mean(np.abs(residual) <= limit)) for limit in (0.5, 1, 2))),
               ('Spearman rho of manual with STRUDL elongation', f'{spearmanr(manual, strudl)[0]:.2f}'),
               ('Median of the per-track median residuals',
                f"{np.median(track_medians):+.2f} deg (IQR {np.percentile(track_medians, 25):+.2f} "
                f"to {np.percentile(track_medians, 75):+.2f})"),
               ('Tracks with a positive median residual', _percent(np.mean(track_medians > 0)))]

    for elongation in _RETENTION_REPORTED:
        at = int(np.argmin(np.abs(_RETENTION_GRID - elongation)))
        band = f' [{low[at] * 100:.0f}, {high[at] * 100:.0f}]' if valid[at] else ''
        metrics.append((f'Retention at {elongation} deg',
                        f'{_percent(retention[at])}{band} (n = {n_manual[at]})'))

    metrics += [('Median manual track end', f'{np.median(spans[:, 1]):.1f} deg'),
                ('Manual tracks reaching 20 deg', int((spans[:, 1] >= 20).sum())),
                ('Manual tracks reaching 24 deg', int((spans[:, 1] >= 24).sum())),
                ('Median STRUDL track end', f'{np.median(spans[:, 3]):.1f} deg'),
                ('Farthest STRUDL point', f'{spans[:, 3].max():.1f} deg'),
                ('Pairs whose STRUDL track ends first', _percent(np.mean(spans[:, 3] < spans[:, 1]))),
                ('Tracks starting above 5 deg, STRUDL / manual',
                 f'{int((spans[:, 2] > 5).sum())} / {int((spans[:, 0] > 5).sum())}')]

    metrics += [(f'Residual bin {low_edge}-{high_edge} deg',
                 f'{count} points | ' + ' / '.join(f'{value:.2f}' for value in row))
                for low_edge, high_edge, count, row in zip(_RESIDUAL_BIN_EDGES[:-1], _RESIDUAL_BIN_EDGES[1:],
                                                           counts, quantiles)]
    metrics.append(('Spearman rho of the residual with manual elongation', f'{spearmanr(residual, manual)[0]:+.2f}'))

    append_extra_results(save_path, 'STRUDL tracking against manual tracks', explanation, metrics)


if __name__ == '__main__':

    SAVE_PLOT_PAPER_PATH = 'paper_plots/'
    # copies without annotations, whose numbers the manuscript text carries instead
    SAVE_PLOT_PAPER_BARE_PATH = 'paper_plots/paper_plots_bare/'

    color_dict = {
        "geosphere_purple": '#701F80',
        "geosphere_violet": '#5833FE',
        "geosphere_yellow": '#F9F200',
        "geosphere_orange": '#F29707',
        # corporate design palette, with 70 / 40 / 15 % tints over white
        "geosphere_midnight_green": '#052E37',
        "geosphere_midnight_green_70": '#546D73',
        "geosphere_midnight_green_40": '#9DABAE',
        "geosphere_midnight_green_15": '#DAE0E1',
        "geosphere_lime": '#BFCE40',
        "geosphere_lime_15": '#F6F8DC',
        # 40 % Lime over black; the design document gives tints only
        "geosphere_lime_shade": '#4C521A',
        # Lime and Midnight Green in equal parts
        "geosphere_lime_midnight_mix": '#627E3C',
    }

    # sizes as printed; each figure scales them by its width against PRINT_WIDTH_IN
    font_params = {'ticks_fontsize': 8,
                   'annotation_fontsize': 8,
                   'legend_fontsize': 9,
                   'label_fontsize': 10,
                   'heading_fontsize': 11}

    # creates SAVE_PLOT_PAPER_PATH too
    os.makedirs(SAVE_PLOT_PAPER_BARE_PATH, exist_ok=True)

    # every run rebuilds extra_results.txt, whose sections are only ever appended
    if os.path.exists(SAVE_PLOT_PAPER_PATH + 'extra_results.txt'):
        os.remove(SAVE_PLOT_PAPER_PATH + 'extra_results.txt')

    write_helcats_extra_results('STRUDL_Tracking_Analysis/data/HELCATS_strudl_match_statistics.json',
                                SAVE_PLOT_PAPER_PATH)

    DATA_DONKI_PATH = 'STRUDL_Tracking_Analysis/data/DONKI_cme_analyses_matched.json'

    donki_df_dedupe = load_donki_data(DATA_DONKI_PATH)

    DATA_STRUDL_CMES_PATH = 'STRUDL_Tracking_Analysis/data/STRUDL_cmes.json'
    DATA_OVERLAPS_PATH = 'STRUDL_Tracking_Analysis/data/DONKI_cme_hi1_overlaps.json'

    # built once, since it queries JPL Horizons
    fn_analysis_prepared = _fn_analysis_populations(donki_df_dedupe,
                                                    strudl_cmes_path=DATA_STRUDL_CMES_PATH,
                                                    overlaps_path=DATA_OVERLAPS_PATH)

    for save_path, annotate in ((SAVE_PLOT_PAPER_PATH, True), (SAVE_PLOT_PAPER_BARE_PATH, False)):
        fn_summary = make_strudl_fn_analysis_plot_v2(fn_analysis_prepared,
                                                     color_dict=color_dict,
                                                     font_params=font_params,
                                                     SAVE_PLOT_PAPER_PATH=save_path,
                                                     bin_width_deg=45.0,
                                                     annotate=annotate)
        strata_summary = make_strudl_overlap_strata_plot(fn_analysis_prepared,
                                                         color_dict=color_dict,
                                                         font_params=font_params,
                                                         SAVE_PLOT_PAPER_PATH=save_path,
                                                         annotate=annotate)

    write_strudl_detection_table(fn_analysis_prepared, SAVE_PLOT_PAPER_PATH)
    write_fn_extra_results(fn_analysis_prepared, fn_summary, strata_summary, SAVE_PLOT_PAPER_PATH)

    DATA_PAIRED_TRACKS_PATH = 'STRUDL_Tracking_Analysis/data/manual_vs_strudl_tracks.json'

    make_strudl_tracking_performance_plot(paired_tracks_path=DATA_PAIRED_TRACKS_PATH,
                                          color_dict=color_dict,
                                          font_params=font_params,
                                          SAVE_PLOT_PAPER_PATH=SAVE_PLOT_PAPER_PATH)

    write_tracking_extra_results(DATA_PAIRED_TRACKS_PATH, SAVE_PLOT_PAPER_PATH)

    make_donki_venn_plot(donki_df_dedupe, color_dict=color_dict, font_params=font_params, SAVE_PLOT_PAPER_PATH=SAVE_PLOT_PAPER_PATH)

    contingency = geometry_skill_summary(donki_df_dedupe)

    make_performance_diagram(contingency, color_dict=color_dict, font_params=font_params,
                             SAVE_PLOT_PAPER_PATH=SAVE_PLOT_PAPER_PATH)

    write_alert_table(contingency, SAVE_PLOT_PAPER_PATH)
    write_alert_extra_results(contingency, SAVE_PLOT_PAPER_PATH)

    pipeline_label_dict = {
        "elevohi_uncorrected_label": "STRUDL-ELEvoHI",
        "elevohi_corrected_label": "Manual-ELEvoHI"
    }

    strudl_df = load_forecast_results('ELEvoHI/results/elevohi_ensembles_results_raw.json')
    manual_df = load_forecast_results('ELEvoHI/results/elevohi_ensembles_results_cleaned.json')

    forecast_error = make_forecast_error_figure(
        manual_df, strudl_df, paired_tracks_path=DATA_PAIRED_TRACKS_PATH,
        pipeline_label_dict=pipeline_label_dict, color_dict=color_dict,
        font_params=font_params, SAVE_PLOT_PAPER_PATH=SAVE_PLOT_PAPER_PATH)

    make_forecast_error_figure(
        manual_df, strudl_df, paired_tracks_path=DATA_PAIRED_TRACKS_PATH,
        pipeline_label_dict=pipeline_label_dict, color_dict=color_dict,
        font_params=font_params, SAVE_PLOT_PAPER_PATH=SAVE_PLOT_PAPER_BARE_PATH,
        annotate=False)

    write_forecast_table(forecast_error, SAVE_PLOT_PAPER_PATH)
    write_forecast_extra_results(forecast_error, SAVE_PLOT_PAPER_PATH)
