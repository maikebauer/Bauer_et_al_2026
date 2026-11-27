import helper_functions
import os
import json
import datetime
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from sunpy.coordinates.ephemeris import get_horizons_coord
from sunpy.coordinates import HeliographicStonyhurst
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy import units as u
import pandas as pd
import numpy as np
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ELEvoHI'))
import functions as elevohi_functions


def get_horizons_coord_chunked(body, time_grid, max_points=9000):
    """
    `get_horizons_coord` for a time grid of any length.

    sunpy rejects explicit lists of 10,000 or more times, and its start/stop/step form sets the
    bounds in TDB, which shifts the returned times ~69 s off the UTC grid. Chunking the explicit
    list keeps every obstime on the requested grid.
    """

    if len(time_grid) < max_points:
        return get_horizons_coord(body, time_grid)

    chunks = [get_horizons_coord(body, time_grid[i:i + max_points]).spherical
              for i in range(0, len(time_grid), max_points)]

    # rebuilt rather than concatenated: astropy rejects chunks whose frames carry their own obstime
    return SkyCoord(np.concatenate([chunk.lon.to_value(u.deg) for chunk in chunks]) * u.deg,
                    np.concatenate([chunk.lat.to_value(u.deg) for chunk in chunks]) * u.deg,
                    np.concatenate([chunk.distance.to_value(u.AU) for chunk in chunks]) * u.AU,
                    frame=HeliographicStonyhurst(obstime=time_grid))

def get_combined_cme_ips_df(file_path_donki_cmes, file_path_donki_ips):
    """Load (downloading if missing) the DONKI CMEs and IPS and return the joined CME analyses."""

    if not os.path.exists(file_path_donki_cmes):
        os.makedirs(os.path.dirname(file_path_donki_cmes), exist_ok=True)
        helper_functions.download_donki_data(file_path_donki_cmes, 'CME')

    if not os.path.exists(file_path_donki_ips):
        os.makedirs(os.path.dirname(file_path_donki_ips), exist_ok=True)
        helper_functions.download_donki_data(file_path_donki_ips, 'IPS')

    donki_df_cmes = pd.read_json(file_path_donki_cmes)
    donki_df_ips = pd.read_json(file_path_donki_ips)

    joint_df = helper_functions.join_donki_cme_ips_data(donki_df_cmes, donki_df_ips)

    return helper_functions.get_cme_analyses_df(joint_df)

def get_donki_strudl_match_json(output_file_strudl_cmes, analyses_only_df, strudl_dict,
                                central_pa_tracks, sta_radii_au, sc='A',
                                window_pad_minutes=40, threshold_fpf_minutes=60*3):
    """
    Match STRUDL tracks to DONKI CMEs under the HI-1A-entry and Fixed-Phi criteria.

    Writes the STRUDL start times to `output_file_strudl_cmes`. `central_pa_tracks` are the
    tracks cut at their central position angle and `sta_radii_au` STEREO-A's distance per track,
    both for the Fixed-Phi fits.
    """

    df_strudl = helper_functions.convert_strudl_output_start_time_only(sc=sc, strudl_dict=strudl_dict)

    os.makedirs(os.path.dirname(output_file_strudl_cmes), exist_ok=True)
    df_strudl.to_json(output_file_strudl_cmes, orient='records')

    df_strudl = helper_functions.add_fpf_fits(df_strudl, central_pa_tracks, sta_radii_au)

    return helper_functions.get_matching_cmes(df_pred=df_strudl, df_analyses=analyses_only_df,
                                              window_pad_minutes=window_pad_minutes,
                                              threshold_fpf=threshold_fpf_minutes)

def make_elevohi_input_tracks(output_file_strudl_tracks_with_parameters, file_path_donki_joint,
                              strudl_track_dictionary):
    """
    Write one ELEvoHI input record per DONKI CME matched to a STRUDL track.

    `strudl_track_dictionary` holds the tracks cut at the Earth position angle. phi comes from
    the ecliptic apex (`longitudeCorrected`) because ELCon's geometry is two-dimensional. CMEs
    without an ecliptic correction cannot be forecast and are skipped.
    """

    os.makedirs(os.path.dirname(output_file_strudl_tracks_with_parameters), exist_ok=True)

    donki_df = pd.read_json(file_path_donki_joint)

    # sorted up front so STEREO-A is queried at each track's actual first measurement
    tracks_sorted = {}
    for sid in strudl_track_dictionary.keys():
        sort_order = np.argsort(strudl_track_dictionary[sid]['time']).astype(int)
        time_sorted = np.array(strudl_track_dictionary[sid]['time'])[sort_order]
        elon_sorted = np.array(strudl_track_dictionary[sid]['elongation'])[sort_order]

        if len(np.unique(time_sorted)) != len(time_sorted):
            sorted_dates_unique = []
            sorted_elon_unique = []

            unique_dates, unique_counts = np.unique(time_sorted, return_counts=True)

            for i in range(len(unique_dates)):
                sorted_dates_unique.append(unique_dates[i])

                if unique_counts[i] > 1:
                    sorted_elon_unique.append(np.mean(elon_sorted[np.where(time_sorted == unique_dates[i])]))
                else:
                    sorted_elon_unique.append(elon_sorted[i])

            sorted_dates_unique = np.array(sorted_dates_unique)
            sorted_elon_unique = np.array(sorted_elon_unique)

        else:
            sorted_dates_unique = np.copy(time_sorted)
            sorted_elon_unique = np.copy(elon_sorted)

        tracks_sorted[sid] = (sorted_dates_unique, sorted_elon_unique)

    track_keys = list(strudl_track_dictionary.keys())
    stereo_heeq_lons = helper_functions.get_stereo_heeq_lon([tracks_sorted[key][0][0] for key in track_keys], sc='A')
    stereo_heeq_lons_dict = {key: stereo_heeq_lons[i] for i, key in enumerate(track_keys)}

    strudl_tracks_with_parameters = []
    for sid in track_keys:
        if sid in donki_df['associatedStrudlID'].values:
            associated_rows = donki_df[donki_df['associatedStrudlID'] == sid]
            for _, row in associated_rows.iterrows():

                cme_lon = row['longitudeCorrected']
                halfwidth = row['halfAngleCorrected']

                if cme_lon is None or halfwidth is None or pd.isna(cme_lon) or pd.isna(halfwidth):
                    continue

                sorted_dates_unique, sorted_elon_unique = tracks_sorted[sid]

                sta_lon = stereo_heeq_lons_dict[sid]
                donki_phi, donki_phi_signed = elevohi_functions.phi_from_longitudes(sta_lon, cme_lon)
                donki_phi = float(donki_phi)

                phi_flags = elevohi_functions.check_phi(donki_phi, halfwidth,
                                      max_elongation_deg=float(np.max(sorted_elon_unique)))

                record = {'cmeID_strudl': sid,
                          'cmeID_elevo': row['associatedActivityID'],
                          'featureCode': row['featureCode'],
                          'L1_ist_obs': row['earthArrivalTime'],
                          'phi': donki_phi,
                          'phiSignedSep': float(donki_phi_signed),
                          'cmeLonHeeq': float(cme_lon),
                          'staLonHeeq': float(sta_lon),
                          'phiRefTime': sorted_dates_unique[0],
                          'vinit': row['speed'],
                          'halfwidth': halfwidth,
                          'time_21_5Rs': row['time21_5'],
                          'time': sorted_dates_unique,
                          'elongation': sorted_elon_unique,
                          'pa': strudl_track_dictionary[sid]['pa']
                          }
                record.update(phi_flags)

                strudl_tracks_with_parameters.append(record)

    strudl_tracks_with_parameters = pd.DataFrame(strudl_tracks_with_parameters)
    strudl_tracks_with_parameters.to_json(output_file_strudl_tracks_with_parameters, orient='records', date_format='iso')


def _correct_one(task):
    """Worker for get_corrected_initial_distance; must stay module-level to be picklable."""
    edge_distance, angular_width, lon, lat, time_str, earth_coord, stereo_coord = task
    return helper_functions.calculate_corrected_initial_distance(
        edge_distance, angular_width, lon, lat, time_str, earth_coord,
        make_plot=False, stereo_coords=stereo_coord)


def get_corrected_initial_distance(donki_df, timeframe, n_workers=None):
    """
    Add the ecliptic-corrected initial distance, half-width and longitude, and the arrival test.

    Writes 'rinitCorrected', 'halfAngleCorrected', 'longitudeCorrected' and
    'arrivalEllipsePossibleCorrected' for the CMEs within `timeframe`; None or False elsewhere.
    """

    rinit_corrected_list = []
    hw_corrected_list = []
    lon_corrected_list = []

    start_time = datetime.datetime.strptime(timeframe[0], '%Y-%m-%dT%H:%MZ')
    end_time = datetime.datetime.strptime(timeframe[1], '%Y-%m-%dT%H:%MZ')
    considered_times = donki_df[(donki_df['time21_5'] >= timeframe[0]) & (donki_df['time21_5'] <= timeframe[1]) & (donki_df['longitude'].notna()) & (donki_df['latitude'].notna()) & (donki_df['halfAngle'].notna())]['time21_5'].values

    considered_times = [datetime.datetime.strptime(time_str, '%Y-%m-%dT%H:%MZ') for time_str in considered_times]
    earth_coords = get_horizons_coord('399', considered_times)

    stereo_coords = get_horizons_coord('STEREO-A', considered_times)

    # the skip conditions must mirror the considered_times filter, since valid_row_count
    # indexes into the ephemeris arrays built from it
    edge_distance = 21.5
    tasks = []
    is_valid_row = []
    valid_row_count = 0
    for _, row in donki_df.iterrows():

        if row['time21_5'] == 'NaT' or pd.isna(row['longitude']) or pd.isna(row['latitude']) or pd.isna(row['halfAngle']):
            is_valid_row.append(False)
            continue

        time_date = datetime.datetime.strptime(row['time21_5'], '%Y-%m-%dT%H:%MZ')
        if time_date < start_time or time_date > end_time:
            is_valid_row.append(False)
            continue

        is_valid_row.append(True)
        tasks.append((edge_distance, row['halfAngle']*2, row['longitude'], row['latitude'],
                      row['time21_5'], earth_coords[valid_row_count], stereo_coords[valid_row_count]))
        valid_row_count += 1

    # 'spawn' keeps each worker's VTK state clean instead of inheriting the parent's via fork
    print(f"Correcting initial distance for {len(tasks)} CMEs on {n_workers or os.cpu_count()} workers...")
    results = []
    if tasks:
        with ProcessPoolExecutor(max_workers=n_workers,
                                 mp_context=multiprocessing.get_context('spawn')) as executor:
            for i, result in enumerate(executor.map(_correct_one, tasks, chunksize=4), start=1):
                results.append(result)
                if i % 100 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)} done")

    results_iter = iter(results)
    for valid in is_valid_row:
        r_corr, hw_corr, lon_corr = next(results_iter) if valid else (None, None, None)
        rinit_corrected_list.append(r_corr)
        hw_corrected_list.append(hw_corr)
        lon_corrected_list.append(lon_corr)

    donki_df['rinitCorrected'] = rinit_corrected_list
    donki_df['halfAngleCorrected'] = hw_corrected_list
    donki_df['longitudeCorrected'] = lon_corrected_list

    arrival_list_corrected = []
    for _, row in donki_df.iterrows():
        if (row['rinitCorrected'] is None or row['rinitCorrected'] == 0 or
                row['longitudeCorrected'] is None or row['halfAngleCorrected'] is None):
            arrival_list_corrected.append(False)
        else:
            arrival_list_corrected.append(bool(np.abs(row['longitudeCorrected']) < row['halfAngleCorrected']))

    donki_df['arrivalEllipsePossibleCorrected'] = arrival_list_corrected

    return donki_df


def _fov_one(task):
    """Worker for get_hi1a_fov_possible; must stay module-level to be picklable."""
    (cme, time_grid, sta_coords_grid, earth_coords_grid, max_age_days, window_max_age_days,
     transit_cap_hours) = task

    extrapol = helper_functions.cme_trajectory_extrapolate(cme)
    extrapolate_rsun = extrapol[1]

    entry_time, entry_distance, early_time, late_time = helper_functions.hi1a_fov_entry_window(
        cme, time_grid, sta_coords_grid, earth_coords_grid, max_age_days=max_age_days,
        window_max_age_days=window_max_age_days)

    if entry_time is None:
        return None, None, None, None, float(extrapolate_rsun), None, None

    exit_time, exit_distance = helper_functions.hi1a_fov_exit_time(
        cme, time_grid, sta_coords_grid, entry_time,
        transit_cap_hours=transit_cap_hours, extrapol=extrapol)

    return (entry_time.strftime('%Y-%m-%dT%H:%MZ'), float(entry_distance),
            early_time.strftime('%Y-%m-%dT%H:%MZ'),
            None if late_time is None else late_time.strftime('%Y-%m-%dT%H:%MZ'),
            float(extrapolate_rsun),
            None if exit_time is None else exit_time.strftime('%Y-%m-%dT%H:%MZ'),
            None if exit_distance is None else float(exit_distance))


def get_hi1a_fov_possible(donki_df, timeframe=[], max_age_days=2.0, window_max_age_days=5.0,
                          dt_minutes=20, n_workers=None,
                          helcats_catalogue_path='./data/HCME_WP3_V06.json',
                          helcats_profile_dir='./data/HCME_WP3_V06_TE_PROFILES'):
    """
    Add when, and whether, each CME's DONKI lemniscate enters and leaves STEREO-A HI-1's FOV.

    Columns written:
    - 'predictedFirstHI1Atime' / 'predictedFirstHI1AdistanceRsun': entry time and apex distance.
    - 'predictedFirstHI1AtimeEarly' / 'predictedFirstHI1AtimeLate': entry times of the fastest
      and slowest plausible speed, since the DONKI speed is uncertain. STRUDL matching uses this
      window. 'predictedFirstHI1ApivotRsun' is the radius the speed variants pivot at.
    - 'couldBeInHI1AFov': the fastest speed enters within `max_age_days`. The slower ones are
      followed to `window_max_age_days` so the window stays defined.
    - 'predictedLastHI1Atime' / 'predictedLastHI1AdistanceRsun': exit time and apex distance.
      Exit uses the apex alone, since a wide CME's flank stays in view long after its front has
      passed, and is capped at the 95th percentile of HELCATS WP3 transit times for CMEs whose
      apex never leaves (see helper_functions.hi1a_transit_time_cap).
    """

    valid_mask = (donki_df['longitude'].notna() & donki_df['latitude'].notna() &
                  donki_df['halfAngle'].notna() & donki_df['speed'].notna() &
                  (donki_df['time21_5'] != 'NaT'))

    if len(timeframe) == 2:
        time_in_range = ((donki_df["time21_5"] >= timeframe[0]) & (donki_df["time21_5"] <= timeframe[1]))
        valid_mask = valid_mask & time_in_range

    if not valid_mask.any():
        donki_df['couldBeInHI1AFov'] = False
        donki_df['predictedFirstHI1Atime'] = None
        donki_df['predictedFirstHI1AdistanceRsun'] = None
        donki_df['predictedFirstHI1AtimeEarly'] = None
        donki_df['predictedFirstHI1AtimeLate'] = None
        donki_df['predictedFirstHI1ApivotRsun'] = None
        donki_df['predictedLastHI1Atime'] = None
        donki_df['predictedLastHI1AdistanceRsun'] = None
        return donki_df

    times21_5 = pd.to_datetime(donki_df.loc[valid_mask, 'time21_5'], format='%Y-%m-%dT%H:%MZ', utc=True)
    start_times = pd.to_datetime(donki_df.loc[valid_mask, 'associatedCMEstartTime'],format='%Y-%m-%dT%H:%MZ', utc=True, errors='coerce')

    scan_starts = start_times.fillna(times21_5).combine(times21_5, min)

    transit_cap_hours = helper_functions.hi1a_transit_time_cap(helcats_catalogue_path,
                                                               helcats_profile_dir)
    print(f"HI-1A transit time capped at {transit_cap_hours:.1f} h "
          "(95th percentile of the HELCATS WP3 STEREO-A tracks)")

    # extends past the latest entry window to leave room for the capped exit scan
    grid_start = scan_starts.min()
    grid_end = (times21_5.max() + pd.Timedelta(days=window_max_age_days)
                + pd.Timedelta(hours=transit_cap_hours))
    grid_index = pd.date_range(grid_start, grid_end, freq=f'{dt_minutes}min')
    time_grid = Time(grid_index.to_pydatetime())

    print(f"Fetching STEREO-A and Earth ephemerides for {len(time_grid)} time steps...")
    sta_coords_grid = get_horizons_coord_chunked('STEREO-A', time_grid)
    earth_coords_grid = get_horizons_coord_chunked('399', time_grid)

    tasks = []
    is_valid_row = []
    for row_id, row in donki_df.iterrows():
        if not valid_mask.loc[row_id]:
            is_valid_row.append(False)
            continue

        is_valid_row.append(True)

        cme = {'time21_5': row['time21_5'], 'longitude': row['longitude'],
               'latitude': row['latitude'], 'halfAngle': row['halfAngle'],
               'speed': row['speed'],
               'associatedCMEstartTime': row.get('associatedCMEstartTime')}

        window_start = grid_index.searchsorted(scan_starts.loc[row_id], side='left')
        window_end = grid_index.searchsorted(times21_5.loc[row_id]
                                             + pd.Timedelta(days=window_max_age_days)
                                             + pd.Timedelta(hours=transit_cap_hours),
                                             side='right')
        window = slice(window_start, window_end)

        tasks.append((cme, time_grid[window], sta_coords_grid[window], earth_coords_grid[window],
                      max_age_days, window_max_age_days, transit_cap_hours))

    print(f"Testing {len(tasks)} CMEs against the HI-1A FOV on {n_workers or os.cpu_count()} workers...")
    results = []
    if tasks:
        with ProcessPoolExecutor(max_workers=n_workers,
                                 mp_context=multiprocessing.get_context('spawn')) as executor:
            for i, result in enumerate(executor.map(_fov_one, tasks, chunksize=4), start=1):
                results.append(result)
                if i % 200 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)} done")

    results_iter = iter(results)
    entry_times = []
    entry_distances = []
    early_times = []
    late_times = []
    pivot_radii = []
    exit_times = []
    exit_distances = []

    for valid in is_valid_row:
        (entry_time, entry_distance, early_time, late_time, extrapolate_rsun,
         exit_time, exit_distance) = (
            next(results_iter) if valid else (None, None, None, None, None, None, None))
        entry_times.append(entry_time)
        entry_distances.append(entry_distance)
        early_times.append(early_time)
        late_times.append(late_time)
        pivot_radii.append(extrapolate_rsun)
        exit_times.append(exit_time)
        exit_distances.append(exit_distance)

    donki_df['predictedFirstHI1Atime'] = entry_times
    donki_df['predictedFirstHI1AdistanceRsun'] = entry_distances
    donki_df['predictedFirstHI1AtimeEarly'] = early_times
    donki_df['predictedFirstHI1AtimeLate'] = late_times
    donki_df['predictedFirstHI1ApivotRsun'] = pivot_radii
    donki_df['predictedLastHI1Atime'] = exit_times
    donki_df['predictedLastHI1AdistanceRsun'] = exit_distances

    donki_df['couldBeInHI1AFov'] = [early_time is not None for early_time in early_times]

    transits = ((pd.to_datetime(pd.Series(exit_times), format='%Y-%m-%dT%H:%MZ', utc=True)
                 - pd.to_datetime(pd.Series(entry_times), format='%Y-%m-%dT%H:%MZ', utc=True))
                .dt.total_seconds() / 3600.0).dropna()
    if not transits.empty:
        at_cap = int((transits >= transit_cap_hours - dt_minutes / 60.0).sum())
        print(f"HI-1A transits: {len(transits)} computed, median {transits.median():.1f} h, "
              f"{at_cap} reaching the {transit_cap_hours:.1f} h cap")

    return donki_df

OVERLAP_COEFFICIENT_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)


def _nan_safe(reducer, values):
    """`reducer` over the finite entries of `values`, NaN when there are none."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]

    return np.nan if finite.size == 0 else reducer(finite)


def _as_json_float(value):
    """A plain float, or None so that to_json writes null rather than a bare NaN token."""
    value = float(value)

    return value if np.isfinite(value) else None


def _cme_front_one(task):
    """
    Worker for get_hi1a_overlaps; must stay module-level to be picklable.

    Returns plain arrays (PA start, PA width, leading-edge profile per step), because under
    'spawn' a class defined here would pickle as __main__.X and fail to resolve in the parent.
    """
    cme, times, sta_coords, earth_coords = task

    extrapol = helper_functions.cme_trajectory_extrapolate(cme)
    t_extrapol, r_extrapol = extrapol

    starts = np.full(len(times), np.nan)
    widths = np.zeros(len(times))
    leading_edges = np.full((len(times), helper_functions.N_PA_BINS), np.nan, dtype=np.float32)

    for i, (t, sta, earth) in enumerate(zip(times, sta_coords, earth_coords)):
        apex_distance = r_extrapol + cme['speed'] * (t - t_extrapol).to_value(u.s) / helper_functions.RSUN_KM
        if apex_distance <= 1.0:
            continue

        front = helper_functions.cme_front_hi1a(cme, apex_distance, sta, earth)
        if front.pa_start is not None:
            starts[i] = front.pa_start
            widths[i] = front.pa_width
            leading_edges[i] = front.leading_edge

    return starts, widths, leading_edges


def get_hi1a_overlaps(donki_df, output_path, dt_minutes=20, n_workers=None,
                      coefficient_grid=OVERLAP_COEFFICIENT_GRID):
    """
    Measure, for every CME pair sharing time in HI-1A's FOV, how much they could obscure each other.

    Writes one row per pair to `output_path`:
    - Position-angle overlap as the overlap coefficient, |intersection| / min(extent), not IoU,
      since a narrow CME inside a wide one is fully hidden but scores ~0.2 on IoU. Reported as
      the median over the shared window, which brief edge slivers cannot move; the peak is
      kept as a diagnostic.
    - `medianElongationSeparation` of the leading edges, since fronts at the same PA but far
      apart in elongation are plainly separate (see helper_functions.leading_edge_separation).
    - `minutesAboveCoefficient` per `coefficient_grid` value, so any (coefficient, duration)
      threshold is a lookup afterwards. Durations are resolved to `dt_minutes`.

    Returns `status_df`, one row per visible CME, saying whether it was evaluated and how many
    pairs it has. The pair table alone cannot tell an isolated CME from an unevaluated one.
    """
    all_entries = pd.to_datetime(donki_df['predictedFirstHI1Atime'], format='%Y-%m-%dT%H:%MZ',
                                 utc=True, errors='coerce')
    all_exits = pd.to_datetime(donki_df['predictedLastHI1Atime'], format='%Y-%m-%dT%H:%MZ',
                               utc=True, errors='coerce')

    # a CME seen only by its flank once its apex had left the field has no leading-edge transit
    has_window = (donki_df['couldBeInHI1AFov'].fillna(False).astype(bool)
                  & all_entries.notna() & all_exits.notna() & (all_exits > all_entries))

    cmes = donki_df[has_window].copy()
    entries = all_entries[has_window]
    exits = all_exits[has_window]

    order = np.argsort(entries.to_numpy())
    cmes = cmes.iloc[order]
    entries = entries.iloc[order]
    exits = exits.iloc[order]

    grid_index = pd.date_range(entries.min(), exits.max(), freq=f'{dt_minutes}min')
    time_grid = Time(grid_index.to_pydatetime())

    print(f"Fetching STEREO-A and Earth ephemerides for {len(time_grid)} time steps...")
    sta_coords_grid = get_horizons_coord_chunked('STEREO-A', time_grid)
    earth_coords_grid = get_horizons_coord_chunked('399', time_grid)

    tasks = []
    slices = []
    for row_id, row in cmes.iterrows():
        window_start = grid_index.searchsorted(entries.loc[row_id], side='left')
        window_end = grid_index.searchsorted(exits.loc[row_id], side='right')
        window = slice(window_start, window_end)
        slices.append((window_start, window_end))

        cme = {'time21_5': row['time21_5'], 'longitude': row['longitude'],
               'latitude': row['latitude'], 'halfAngle': row['halfAngle'],
               'speed': row['speed'],
               'associatedCMEstartTime': row.get('associatedCMEstartTime')}

        tasks.append((cme, time_grid[window], sta_coords_grid[window], earth_coords_grid[window]))

    print(f"Measuring the HI-1A position angle extent of {len(tasks)} CMEs on "
          f"{n_workers or os.cpu_count()} workers...")
    extents = []
    if tasks:
        with ProcessPoolExecutor(max_workers=n_workers,
                                 mp_context=multiprocessing.get_context('spawn')) as executor:
            for i, result in enumerate(executor.map(_cme_front_one, tasks, chunksize=4), start=1):
                extents.append(result)
                if i % 200 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)} done")

    activity_ids = cmes['associatedActivityID'].tolist()
    rows = []

    for a in range(len(tasks)):
        start_a, end_a = slices[a]
        for b in range(a + 1, len(tasks)):
            start_b, end_b = slices[b]

            # sorted by entry, so once b starts after a ends no later b can overlap
            if start_b >= end_a:
                break

            first = max(start_a, start_b)
            last = min(end_a, end_b)
            if last <= first:
                continue

            extent_a = extents[a]
            extent_b = extents[b]

            coefficients = []
            widths_a = []
            widths_b = []
            separations = []
            shared_bins = []
            elons_a = []
            elons_b = []
            for step in range(first, last):
                width_a = extent_a[1][step - start_a]
                width_b = extent_b[1][step - start_b]
                widths_a.append(width_a)
                widths_b.append(width_b)

                # before the zero-width test, so the per-step lists stay as long as coefficients
                separation, n_bins, elon_a, elon_b = helper_functions.leading_edge_separation(
                    extent_a[2][step - start_a], extent_b[2][step - start_b])
                separations.append(separation)
                shared_bins.append(n_bins)
                elons_a.append(elon_a)
                elons_b.append(elon_b)

                smaller = min(width_a, width_b)
                if smaller <= 0:
                    coefficients.append(0.0)
                    continue

                overlap = helper_functions.circular_overlap(
                    (extent_a[0][step - start_a], width_a),
                    (extent_b[0][step - start_b], width_b))
                coefficients.append(overlap / smaller)

            coefficients = np.array(coefficients)
            peak = int(np.argmax(coefficients))

            rows.append({
                'cmeIdA': activity_ids[a],
                'cmeIdB': activity_ids[b],
                'sharedWindowStart': grid_index[first].strftime('%Y-%m-%dT%H:%MZ'),
                'sharedWindowEnd': grid_index[last - 1].strftime('%Y-%m-%dT%H:%MZ'),
                'sharedWindowMinutes': float(len(coefficients) * dt_minutes),
                'medianOverlapCoefficient': float(np.median(coefficients)),
                'peakOverlapCoefficient': float(coefficients[peak]),
                'peakOverlapTime': grid_index[first + peak].strftime('%Y-%m-%dT%H:%MZ'),
                'paExtentAmedian': float(np.median(widths_a)),
                'paExtentBmedian': float(np.median(widths_b)),
                'medianElongationSeparation': _as_json_float(_nan_safe(np.nanmedian, separations)),
                'minElongationSeparation': _as_json_float(_nan_safe(np.nanmin, separations)),
                'elonLEAmedian': _as_json_float(_nan_safe(np.nanmedian, elons_a)),
                'elonLEBmedian': _as_json_float(_nan_safe(np.nanmedian, elons_b)),
                'sharedPaBinsMedian': float(np.median(shared_bins)),
                'elongationSeparationSteps': int(np.isfinite(separations).sum()),
                'minutesAboveCoefficient': {
                    f'{value:.2f}': float((coefficients >= value).sum() * dt_minutes)
                    for value in coefficient_grid},
            })

    overlaps_df = pd.DataFrame(rows)

    if len(overlaps_df):
        pair_counts = pd.Series(overlaps_df['cmeIdA'].tolist()
                                + overlaps_df['cmeIdB'].tolist()).value_counts()
    else:
        pair_counts = pd.Series(dtype=int)

    evaluated_ids = set(cmes['associatedActivityID'])
    visible = donki_df[donki_df['couldBeInHI1AFov'].fillna(False).astype(bool)]

    status_rows = []
    for row_id, row in visible.iterrows():
        entry, exit_ = all_entries.loc[row_id], all_exits.loc[row_id]

        if pd.isna(entry) or pd.isna(exit_):
            excluded_reason = 'noTransitWindow'
        elif exit_ <= entry:
            excluded_reason = 'zeroLengthTransit'
        else:
            excluded_reason = None

        cme_id = row['associatedActivityID']
        evaluated = cme_id in evaluated_ids
        n_pairs = int(pair_counts.get(cme_id, 0))

        status_rows.append({
            'associatedActivityID': cme_id,
            'overlapEvaluated': evaluated,
            'overlapExcludedReason': excluded_reason,
            'nOverlapCandidatePairs': n_pairs,
            'overlapIsolated': bool(evaluated and n_pairs == 0),
        })

    status_df = pd.DataFrame(status_rows)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    overlaps_df.to_json(output_path, orient='records')

    if len(overlaps_df):
        print(f"HI-1A overlaps: {len(overlaps_df)} pairs share time in the FOV, "
              f"median overlap coefficient {overlaps_df['medianOverlapCoefficient'].median():.2f}")
    print(f"HI-1A overlap status: {len(status_df)} visible CMEs, "
          f"{int((~status_df['overlapEvaluated']).sum())} excluded, "
          f"{int(status_df['overlapIsolated'].sum())} evaluated but sharing the field with no "
          "other CME")

    return status_df


def add_candidate_flag(donki_df):
    """
    Add 'isCandidate': matched to a STRUDL track, or arrived at Earth with a corrected arrival
    ellipse covering it. These are the CMEs the manual tracking tool works through.
    """

    matched_strudl = donki_df['associatedStrudlID'].notna()
    earth_arrival = (donki_df['hasEarthArrival'].fillna(False).astype(bool)
                     & donki_df['arrivalEllipsePossibleCorrected'].fillna(False).astype(bool))

    donki_df['isCandidate'] = matched_strudl | earth_arrival
    return donki_df


def get_helcats_strudl_statistics(output_file, strudl_dict, timeframe,
                                  helcats_profile_dir='./data/HCME_WP3_V06_TE_PROFILES',
                                  fits_dir='../HI_Data_Processing/Data/stereoa/secchi/L0/img/hi_1/'):
    """
    Detection statistics of STRUDL against the HELCATS WP3 STEREO-A tracks in `timeframe`, as
    CME_ML's evaluate_matches computes them, written to `output_file` with the matched pairs.
    """

    helcats_tracks = helper_functions.get_helcats_tracks(helcats_profile_dir, fits_dir, timeframe)
    matches, unmatched_helcats, unmatched_strudl = helper_functions.match_helcats_strudl(helcats_tracks, strudl_dict)

    true_positives = len(matches)
    false_positives = len(unmatched_strudl)
    false_negatives = len(unmatched_helcats)

    statistics = {'totalCmes': true_positives + false_negatives,
                  'truePositives': true_positives,
                  'falsePositives': false_positives,
                  'falseNegatives': false_negatives,
                  'precision': true_positives / (true_positives + false_positives),
                  'recall': true_positives / (true_positives + false_negatives),
                  'meanStartErrorHours': float(np.mean([match['startErrorHours'] for match in matches.values()])),
                  'meanEndErrorHours': float(np.mean([match['endErrorHours'] for match in matches.values()]))}

    print("HELCATS vs STRUDL: " + ", ".join(f"{key} {value:.2f}" if isinstance(value, float)
                                           else f"{key} {value}" for key, value in statistics.items()))

    statistics['timeframe'] = timeframe
    statistics['matches'] =[{'strudlID': strudl_id, **match} for strudl_id, match in matches.items()]

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as statistics_file:
        json.dump(statistics, statistics_file, indent=2)

if __name__ == "__main__":

    file_path_strudl_segmentation = '../STRUDL/segmentation_dictionary_mean_45_2024_05_01_2026_05_01.npy'

    output_file_strudl_cmes = './data/STRUDL_cmes.json'

    input_file_donki_cmes = './data/DONKI_cmes.json'
    input_file_donki_ips = './data/DONKI_ips.json'

    output_file_donki_joint = './data/DONKI_cme_analyses_matched.json'

    output_file_strudl_tracks_with_parameters = './data/mean_45_2024_05_01_2026_05_01_strudl_tracks.json'
    output_file_overlaps = './data/DONKI_cme_hi1_overlaps.json'
    output_file_helcats_statistics = './data/HELCATS_strudl_match_statistics.json'

    timeframe = ['2024-05-01T00:00Z', '2026-04-30T23:59Z']

    joint_df = get_combined_cme_ips_df(file_path_donki_cmes=input_file_donki_cmes, file_path_donki_ips=input_file_donki_ips)

    visible_df = get_hi1a_fov_possible(joint_df, timeframe=timeframe)

    corrected_df = get_corrected_initial_distance(visible_df, timeframe=timeframe)

    print("Loading STRUDL segmentation dictionary...")
    strudl_dict = np.load(file_path_strudl_segmentation, allow_pickle=True).item()

    get_helcats_strudl_statistics(output_file=output_file_helcats_statistics, strudl_dict=strudl_dict,
                                  timeframe=timeframe)

    central_pa_tracks = helper_functions.convert_strudl_output(strudl_dict, use_central_pa=True, sc='A')
    earth_pa_tracks = helper_functions.convert_strudl_output(strudl_dict, sc='A')

    track_keys = list(central_pa_tracks.keys())
    _, sta_radii = helper_functions.get_stereo_heeq_lon(
        [central_pa_tracks[key]['time'][0] for key in track_keys], sc='A', return_radius=True)
    sta_radii_au = dict(zip(track_keys, sta_radii))

    matched_df = get_donki_strudl_match_json(output_file_strudl_cmes=output_file_strudl_cmes,
                                             analyses_only_df=corrected_df,
                                             strudl_dict=strudl_dict,
                                             central_pa_tracks=central_pa_tracks,
                                             sta_radii_au=sta_radii_au)

    os.makedirs(os.path.dirname(output_file_donki_joint), exist_ok=True)

    # the overlap status goes onto the CME table, so it must run before the table is written;
    # make_elevohi_input_tracks reads the table back from disk, so it must run after
    overlap_status_df = get_hi1a_overlaps(matched_df, output_file_overlaps)

    matched_df = matched_df.merge(overlap_status_df, on='associatedActivityID', how='left')
    matched_df['overlapEvaluated'] = matched_df['overlapEvaluated'].fillna(False).astype(bool)
    matched_df['overlapIsolated'] = matched_df['overlapIsolated'].fillna(False).astype(bool)
    matched_df['nOverlapCandidatePairs'] = matched_df['nOverlapCandidatePairs'].fillna(0).astype(int)
    matched_df['overlapExcludedReason'] = matched_df['overlapExcludedReason'].where(
        matched_df['associatedActivityID'].isin(overlap_status_df['associatedActivityID']),
        'notVisibleInHI1A')

    matched_df = add_candidate_flag(matched_df)

    matched_df.to_json(output_file_donki_joint, orient='records')

    make_elevohi_input_tracks(output_file_strudl_tracks_with_parameters=output_file_strudl_tracks_with_parameters,
                              file_path_donki_joint=output_file_donki_joint,
                              strudl_track_dictionary=earth_pa_tracks)
