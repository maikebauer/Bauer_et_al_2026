import os
import glob
import json
import time
import datetime
import requests
import pandas as pd
import numpy as np
from collections import defaultdict
from sunpy.coordinates.ephemeris import get_horizons_coord
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy import units as u
from astropy import constants as const
from sunpy.coordinates import Helioprojective, HeliographicStonyhurst, HeliocentricEarthEcliptic
import pyvista as pv
from matplotlib.path import Path
from scipy.optimize import linear_sum_assignment
from scipy.optimize import curve_fit
from scipy.spatial import ConvexHull
from sunpy.coordinates.ephemeris import get_body_heliographic_stonyhurst
from typing import NamedTuple

RSUN_KM = 695700.0

# HI-1A nominal geometry, from get_hi_params in HI_Data_Processing/functions.py: boresight
# at 14.0037 deg elongation with a 20.275 deg square field, centred on the ecliptic
HI1A_BORESIGHT_ELON = 14.0037
HI1A_FOV_HALFWIDTH = 20.275 / 2
HI1A_ELON_MIN = HI1A_BORESIGHT_ELON - HI1A_FOV_HALFWIDTH
HI1A_ELON_MAX = HI1A_BORESIGHT_ELON + HI1A_FOV_HALFWIDTH

# mean deg/px from the static WCS of the processed HI-1A images; it varies only 5 % across the field
HI1A_ELONGATION_PER_PIXEL = 0.019711

# STRUDL sees 128 px frames downsampled from the native 1024 px grid
STRUDL_DOWNSAMPLE_FACTOR = 8

# a 30 px native band is 4 px after resizing, plus 2 px a side from each of two disk(2) dilations
STRUDL_ANNOTATION_WIDTH_PX = 12.0

# two annotation bands of width W are disjoint only when their centres are more than W apart,
# so closer fronts fall in one STRUDL mask
ELONGATION_SEPARATION_DEG = (STRUDL_ANNOTATION_WIDTH_PX * STRUDL_DOWNSAMPLE_FACTOR
                             * HI1A_ELONGATION_PER_PIXEL)

# 1 deg bins hold ~5-20 of the 1600 surface points at resolution=40
PA_BIN_DEG = 1.0
N_PA_BINS = int(round(360.0 / PA_BIN_DEG))

# full width of the DONKI speed spread; half of it is the 1-sigma the ELEvo ensemble draws with
# (ELEvo/pred_utils.py), so keep the two in step
SPEED_DELTA_KMS = 115.0

MIN_EXTRAPOLATE_RSUN = 1.0

geosphere_purple = '#701F80'
geosphere_green = '#75CC41'
geosphere_yellow = '#F9F200'
geosphere_orange = '#F29707'
my_pink = '#FF69B4'

def download_donki_data(file_path, data_type, start_date='2000-01-01', chunk_days=59, max_retries=3, request_delay=0.5):
    """
    Download all DONKI records of `data_type` (e.g. 'CME', 'IPS') since `start_date` to one JSON file.

    The API caps a request at 60 days, so the range is fetched in `chunk_days` chunks (at most 59).
    """

    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    end_date = datetime.datetime.now()
    chunk_start = datetime.datetime.strptime(start_date, "%Y-%m-%d")

    all_records = []

    while chunk_start <= end_date:
        chunk_end = min(chunk_start + datetime.timedelta(days=chunk_days), end_date)
        url_donki = ('https://ccmc.gsfc.nasa.gov/DONKI-API/get/'+data_type
                     +'?startDate='+chunk_start.strftime("%Y-%m-%d")
                     +'&endDate='+chunk_end.strftime("%Y-%m-%d"))

        for attempt in range(1, max_retries + 1):
            try:
                response = requests.get(url_donki, timeout=600)
                response.raise_for_status()
                chunk_records = response.json()
                break
            except requests.RequestException as e:
                if attempt == max_retries:
                    raise RuntimeError(f"Failed to download DONKI data for {chunk_start.strftime('%Y-%m-%d')} to {chunk_end.strftime('%Y-%m-%d')}: {e}")
                time.sleep(2)

        if chunk_records:
            all_records.extend(chunk_records)

        chunk_start = chunk_end + datetime.timedelta(days=1)
        time.sleep(request_delay)

    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(all_records, f)

def join_donki_cme_ips_data(donki_df_cmes, donki_df_ips):
    """
    Attach linked IPS events to each CME and keep only its most accurate analyses.

    Adds 'hasEarthArrival' and 'earthArrivalTime' per CME, and to each kept analysis its
    'associatedActivityID', 'associatedCMEstartTime' and the raw 'arrivalEllipsePossible' test.
    """

    for index, row in donki_df_cmes.iterrows():

        has_earth_arrival = False
        if row['linkedEvents'] is not None:
            linked_events = row['linkedEvents'].copy()
            for num_event, linked_event in enumerate(linked_events):
                if 'IPS' in linked_event['activityID']:
                    matching_ips = donki_df_ips[donki_df_ips['activityID'] == linked_event['activityID']]
                    if not matching_ips.empty:
                        linked_events[num_event] = matching_ips.to_dict('records')[0]
                        if matching_ips.to_dict('records')[0]['location'] == 'Earth':
                            has_earth_arrival = True
                            earth_arrival_time = matching_ips.to_dict('records')[0]['eventTime']
                    
            donki_df_cmes.at[index,'linkedEvents'] = linked_events
        
        donki_df_cmes.at[index,'hasEarthArrival'] = has_earth_arrival
        donki_df_cmes.at[index,'earthArrivalTime'] = earth_arrival_time if has_earth_arrival else None

        cme_analyses = [analysis for analysis in row['cmeAnalyses'] if analysis['isMostAccurate']]

        for analysis in cme_analyses:
            if analysis["time21_5"] is not None and analysis["time21_5"].startswith("00"):
                analysis["time21_5"] = analysis["time21_5"].str.replace("^00", "20", regex=True)

            analysis['associatedActivityID'] = row['activityID']
            analysis['associatedCMEstartTime'] = row['startTime']

            analysis['arrivalEllipsePossible'] = False
            if (analysis['longitude']) is not None and analysis['halfAngle'] is not None:
                if np.abs(analysis['longitude']) < analysis['halfAngle']:
                    analysis['arrivalEllipsePossible'] = True

        donki_df_cmes.at[index,'cmeAnalyses'] = cme_analyses

    return donki_df_cmes

def get_cme_analyses_df(df_joint):
    """One row per CME: its leading-edge ('LE') analysis, carrying the CME's Earth arrival."""

    all_analyses = []
    for index, row in df_joint.iterrows():
        for analysis in row['cmeAnalyses']:
            analysis['hasEarthArrival'] = row['hasEarthArrival']
            analysis['earthArrivalTime'] = row['earthArrivalTime']
            all_analyses.append(analysis)

    analyses_df = pd.DataFrame(all_analyses)

    feature_code_priority = {'LE': 0}
    analyses_df['_feature_code_priority'] = analyses_df['featureCode'].map(feature_code_priority)

    analyses_df = analyses_df.dropna(subset=['_feature_code_priority'])
    analyses_df = analyses_df.sort_values('_feature_code_priority')

    analyses_df = analyses_df.drop_duplicates(subset='associatedActivityID', keep='first')
    analyses_df = analyses_df.drop(columns='_feature_code_priority').reset_index(drop=True)

    return analyses_df

def convert_strudl_output(strudl_dict, use_central_pa=False, sc='A'):
    """
    Cut every STRUDL front at one position angle per CME into a time-elongation track.

    The cut is at Earth's position angle at the CME's first frame, or with `use_central_pa` at
    the midpoint of the front's PA extent over the whole track, which is how HIGeoCAT picks its
    J-plot PA. Returns {cme_key: {'track_no', 'time', 'elongation', 'pa', 'sc'}} for CMEs with at
    least one point within 2 deg of that PA.
    """

    pa_array = []

    if use_central_pa:
        for cme_key in strudl_dict.keys():
            pa_min = np.inf
            pa_max = -np.inf

            for t_ind in range(len(strudl_dict[cme_key]['times'])):
                pa_temp = strudl_dict[cme_key]['cme_front_wcs'][t_ind][0]
                pa_min = min(pa_min, np.nanmin(pa_temp))
                pa_max = max(pa_max, np.nanmax(pa_temp))

            pa_array.append((pa_min + pa_max) / 2)

    else:
        for cme_key in strudl_dict.keys():
            cme_start_time = strudl_dict[cme_key]['times'][0]
            earth_pa = get_earth_ecliptic(cme_start_time, sc)
            pa_array.append(earth_pa)

    pa_array = np.array(pa_array)
    
    track_dictionary = {}

    for cme_ind, cme_key in enumerate(strudl_dict.keys()):
        earth_pa = pa_array[cme_ind]
        elon_temp = []
        time_temp = []
        
        for t_ind in range(len(strudl_dict[cme_key]['times'])):
            pa_temp = strudl_dict[cme_key]['cme_front_wcs'][t_ind][0]
            pa_inds = np.where(np.abs(pa_temp - earth_pa) <= 2.)[0]

            if len(pa_inds) > 0:
                elon_temp.append(np.nanmean(strudl_dict[cme_key]['cme_front_wcs'][t_ind][1][pa_inds]))
                time_temp.append(strudl_dict[cme_key]['times'][t_ind])

        if len(time_temp) > 0:
            track_dictionary[cme_key] = {
            'track_no': 'strudl',
            'time': time_temp,
            'elongation': elon_temp,
            'pa': [earth_pa]*len(time_temp),
            'sc': [sc]*len(time_temp)
            }

    return track_dictionary

def get_stereo_heeq_lon(pos_time, sc, return_radius=False):
    """
    HEEQ longitude in degrees of STEREO-`sc` at `pos_time` (one time or a list), as an array.

    With `return_radius`, also its heliocentric distance in AU, from the same Horizons query.
    """

    try:
        iter(pos_time)
    except TypeError:
        pos_time = [pos_time]

    stereo_pos = get_horizons_coord(f'STEREO-{sc}', pos_time)

    stereo_heeq = [SkyCoord(pos).transform_to(HeliographicStonyhurst()) for pos in stereo_pos]
    stereo_heeq_lon = np.array([pos.lon.to(u.deg).value for pos in stereo_heeq])

    if return_radius:
        return stereo_heeq_lon, np.array([pos.radius.to(u.AU).value for pos in stereo_heeq])

    return stereo_heeq_lon

def make_cme_lemniscate(edge_distance, angular_width, lon, lat,resolution=200):
    """Lemniscate CME surface with its apex at `edge_distance` towards (lon, lat), as HEEQ (x, y, z) grids."""

    w_distance = edge_distance * np.tan(np.deg2rad(angular_width / 2))

    theta = np.linspace(0, np.pi/2, resolution)
    phi   = np.linspace(0, 2*np.pi, resolution)
    theta, phi = np.meshgrid(theta, phi)

    x = edge_distance * np.cos(theta)
    y = w_distance * np.cos(theta) * np.sin(theta) * np.cos(phi)
    z = w_distance * np.cos(theta) * np.sin(theta) * np.sin(phi)

    pts = np.vstack([x.ravel(), y.ravel(), z.ravel()])
    
    Rmat = rot_z(lon) @ rot_y(-lat) 
    pts_rot = Rmat @ pts

    xr = pts_rot[0].reshape(x.shape)
    yr = pts_rot[1].reshape(y.shape)
    zr = pts_rot[2].reshape(z.shape)

    return xr, yr, zr

def donki_lemniscate(cme, apex_distance, resolution):
    """Lemniscate of a DONKI CME at `apex_distance`; DONKI gives the half-angle, the lemniscate takes the full width."""
    return np.array(make_cme_lemniscate(apex_distance, 2 * cme["halfAngle"], cme["longitude"],
                                        cme["latitude"], resolution))

def rot_z(lon):
    lon_rad = np.deg2rad(lon)
    return np.array([
        [ np.cos(lon_rad), -np.sin(lon_rad), 0],
        [ np.sin(lon_rad),  np.cos(lon_rad), 0],
        [ 0,            0,           1]
    ])

def rot_y(lat):
    lat_rad = np.deg2rad(lat)
    return np.array([
        [ np.cos(lat_rad), 0, np.sin(lat_rad)],
        [ 0,           1, 0],
        [-np.sin(lat_rad), 0, np.cos(lat_rad)]
    ])


def sphere_to_cart_heeq(r, lat_rad, lon_rad):
    """Convert spherical coordinates (r, lat, lon) to Cartesian coordinates (x, y, z) in HEEQ system."""

    x = r * np.cos(lat_rad) * np.cos(lon_rad)
    y = r * np.cos(lat_rad) * np.sin(lon_rad)
    z = r * np.sin(lat_rad)

    return x, y, z

def cart_heeq_to_sphere(x,y,z):
    """Cartesian HEEQ to (r, lat, lon), angles in radians."""
    r = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arctan2(y,x)
    phi = np.arctan2(z,np.sqrt(x**2 + y**2))
    return r,phi,theta

def ecliptic_normal_heeq(obstime):
    """Unit normal of the ecliptic plane (ecliptic north) in HEEQ Cartesian coordinates.
    """
    pole = SkyCoord(lon=0*u.deg, lat=90*u.deg, distance=1*u.AU,
                    frame=HeliocentricEarthEcliptic(obstime=obstime))
    n = pole.transform_to(HeliographicStonyhurst(obstime=obstime)).cartesian.xyz.value
    return n / np.linalg.norm(n)

def make_circle(radius,center_x, center_y,num_points):
    theta = np.linspace(0, 2 * np.pi, num_points)

    x = center_x + radius * np.cos(theta)
    y = center_y + radius * np.sin(theta)
    return x, y

def make_cme_ellipse(edge_distance, half_width_deg, lon, lat, aspect_ratio_inv=0.7, resolution=100):
    """
    3D CME ellipsoid using ElEvo geometry (Möstl et al. 2015, eqs. 3, 6, 7).

    edge_distance    : apex distance from Sun (Rsun) = R(t)
    half_width_deg   : half angular width lambda (degrees)
    lon, lat         : propagation direction in HEEQ (degrees)
    aspect_ratio_inv : f = b/a, radial-to-lateral semi-axis ratio (default 0.7)
    """
    R   = float(edge_distance)
    f   = float(aspect_ratio_inv)
    lam = np.deg2rad(float(half_width_deg))

    # ElEvo equations
    theta_T = np.arctan(f**2 * np.tan(lam))     
    omega   = np.sqrt((f**2 - 1) * np.cos(theta_T)**2 + 1)               
    b_axis  = R * omega * np.sin(lam) / (np.cos(lam - theta_T) + omega * np.sin(lam))  
    a_axis  = b_axis / f            
    c_dist  = R - b_axis      

    theta = np.linspace(0, np.pi, resolution)
    phi   = np.linspace(0, 2 * np.pi, resolution)
    theta, phi = np.meshgrid(theta, phi)

    x = c_dist + b_axis * np.cos(theta)
    y = a_axis * np.sin(theta) * np.cos(phi) 
    z = f * a_axis * np.sin(theta) * np.sin(phi)

    pts     = np.vstack([x.ravel(), y.ravel(), z.ravel()])
    Rmat    = rot_z(lon)@rot_y(-lat) 

    pts_rot = Rmat @ pts

    xr = pts_rot[0].reshape(x.shape)
    yr = pts_rot[1].reshape(y.shape)
    zr = pts_rot[2].reshape(z.shape)

    return xr, yr, zr

def get_earth_ecliptic(pos_time, sc):
    """Position angle of Earth in degrees as seen from STEREO-`sc` at `pos_time`."""

    earth_pos = get_body_heliographic_stonyhurst('earth', pos_time)
    stereo_pos = get_horizons_coord(f'STEREO-{sc}', pos_time)

    earth_hpc = SkyCoord(earth_pos).transform_to(Helioprojective(observer=stereo_pos))

    earth_x = earth_hpc.Tx.to(u.deg).value*np.pi/180
    earth_y = earth_hpc.Ty.to(u.deg).value*np.pi/180

    earth_pa = np.rad2deg(np.arctan2(-np.cos(earth_y)*np.sin(earth_x), np.sin(earth_y)))
    
    return earth_pa

def calculate_corrected_initial_distance(edge_distance, angular_width, lon, lat, time_str, earth_coord, make_plot=False,stereo_coords=None):
    """
    Correct a DONKI CME to the ecliptic by intersecting its lemniscate with the ecliptic plane.

    The corrected apex longitude is the midpoint of the intersection's longitude span beyond
    3 Rsun, the corrected half-width half that span, and the corrected distance the intersection
    radius nearest the original longitude. Returns (distance, half-width, longitude), or
    (None, None, None) without an intersection. `make_plot` renders the geometry with PyVista.
    """

    color_ellipse = geosphere_green
    color_lemniscate = my_pink
    color_intersection_ecliptic = my_pink
    color_circles='dodgerblue'

    plot_stereo = False

    if make_plot:
        pv.global_theme.multi_rendering_splitting_position = 0.40
        plotter = pv.Plotter(off_screen=False,line_smoothing=True,image_scale=10,shape='2|1')
        plotter.window_size = [2400, 1600]

        plotter.background_color = "white"


    AU_in_Rsun = (1 * u.AU).to(u.solRad).value
    
    x_cme, y_cme, z_cme = make_cme_lemniscate(edge_distance, angular_width, lon, lat,100)
    lemniscate_mesh = pv.StructuredGrid(x_cme, y_cme, z_cme)

    r_sun = 1
    Sun = pv.Sphere(radius=r_sun)

    ex, ey, ez = [earth_coord.radius.value*AU_in_Rsun, np.deg2rad(earth_coord.lat.value), np.deg2rad(earth_coord.lon.value)]
    ecliptic_normal = ecliptic_normal_heeq(earth_coord.obstime)
    ex_cart, ey_cart, ez_cart = sphere_to_cart_heeq(ex, ey, ez)

    Earth = pv.Sphere(radius=1.0*r_sun,center=(ex_cart, ey_cart, ez_cart))

    if plot_stereo:

        stereo_x, stereo_y, stereo_z = [stereo_coords.radius.value*AU_in_Rsun, np.deg2rad(stereo_coords.lat.value), np.deg2rad(stereo_coords.lon.value)]
        stereo_x_cart, stereo_y_cart, stereo_z_cart = sphere_to_cart_heeq(stereo_x, stereo_y, stereo_z)
        sta = pv.Sphere(radius=1.0*r_sun,center=(stereo_x_cart, stereo_y_cart, stereo_z_cart))
    
    x = np.linspace(-1.0*AU_in_Rsun,AU_in_Rsun, 80)
    y = np.linspace(-1.0*AU_in_Rsun,AU_in_Rsun, 80)

    x_ecliptic, y_ecliptic = np.meshgrid(x, y)
    z_ecliptic = - ( ecliptic_normal[0] * x_ecliptic +  ecliptic_normal[1] * y_ecliptic) / ecliptic_normal[2]
    ecliptic = pv.StructuredGrid(x_ecliptic, y_ecliptic, z_ecliptic)

    try:
        intersection, s1_split, s2_split = lemniscate_mesh.extract_surface().triangulate().intersection(ecliptic.extract_surface().triangulate(),False,False,True)
        pts_intersection = intersection.points

    except:
        print("failed first intersection")
        exit()


    radial_distance_intersection,lat_intersection,lon_intersection = cart_heeq_to_sphere(pts_intersection[:,0], pts_intersection[:,1], pts_intersection[:,2])
    lat_intersection = np.rad2deg(lat_intersection)
    lon_intersection = np.rad2deg(lon_intersection)

    max_angle = angular_width
    apex_long = lon

    if len(radial_distance_intersection)>0:

        min_radii = 3.0
        lon_farenough = lon_intersection[radial_distance_intersection>min_radii]

        if lon_farenough.shape[0]>0:

            # arctan2 longitudes wrap at +-180, so unwrap about lon before taking min/max
            delta_lon_farenough = (lon_farenough - lon + 180.0) % 360.0 - 180.0
            min_lon_intersection  = lon + np.min(delta_lon_farenough)
            max_lon_intersection  = lon + np.max(delta_lon_farenough)

            max_angle = (max_lon_intersection-min_lon_intersection)/2.0
            apex_long = (min_lon_intersection + max_angle + 180.0) % 360.0 - 180.0

            delta_lon_all = (lon_intersection - lon + 180.0) % 360.0 - 180.0
            idx_closest_to_mean = np.argmin(np.abs(delta_lon_all))
            radial_closest_to_mean = radial_distance_intersection[idx_closest_to_mean]
            lat_apex = lat_intersection[idx_closest_to_mean]

            x_a,y_a,z_a = sphere_to_cart_heeq(radial_closest_to_mean,np.deg2rad(lat_apex),np.deg2rad(apex_long))

            new_apex2 = pv.Sphere(radius=0.6*r_sun,center=(x_a,y_a,z_a))
            x1,y1,_ =sphere_to_cart_heeq(radial_closest_to_mean,np.deg2rad(lat_apex),np.deg2rad(min_lon_intersection))
            z1 = - ( ecliptic_normal[0] * x1 +  ecliptic_normal[1] * y1) / ecliptic_normal[2]

            arrow_limit_cme_1 = pv.Arrow(
                start=(0.0,0.0,0.0), 
                direction=(x1,y1,z1) , 
                scale=21.5,
                tip_length=0.001,
                tip_radius=0.001,
                shaft_radius=0.01
            )

            x2,y2,_ =sphere_to_cart_heeq(radial_closest_to_mean,np.deg2rad(lat_apex),np.deg2rad(max_lon_intersection))
            z2 = - (ecliptic_normal[0] * x2 +  ecliptic_normal[1] * y2) / ecliptic_normal[2]

            arrow_limit_cme_2 = pv.Arrow(
                start=(0.0,0.0,0.0), 
                direction=(x2,y2,z2), 
                scale=21.5,
                tip_length=0.001,    
                tip_radius=0.001,  
                shaft_radius=0.01 
            )

            x_ell, y_ell, z_ell = make_cme_ellipse(radial_closest_to_mean, max_angle, apex_long, earth_coord.lat.value, resolution=50)
            ellipse = pv.StructuredGrid( x_ell, y_ell, z_ell)

            try:
                intersection2, s1_split, s2_split = ellipse.extract_surface().triangulate().intersection(ecliptic.extract_surface().triangulate(),False,False,True)
            except:
                print("failed second intersection")


        if make_plot:
            # first camera: 90 deg from the propagation direction, on the ecliptic
            first_angle = lon+90.0

            numerator = -(ecliptic_normal[0] * np.cos(np.deg2rad(earth_coord.lon.value)) + ecliptic_normal[1] * np.sin(np.deg2rad(earth_coord.lon.value)))
            latitude_rad = np.arctan2(numerator, ecliptic_normal[2])

            first_x,first_y,_ = sphere_to_cart_heeq(70.0, latitude_rad, np.deg2rad(first_angle))
            first_z = - ( ecliptic_normal[0] * first_x +  ecliptic_normal[1] * first_y) / ecliptic_normal[2]

            second_x,second_y,second_z = sphere_to_cart_heeq(100.0, np.deg2rad(45.0), np.deg2rad(apex_long))
            second_z = - ( ecliptic_normal[0] * second_x +  ecliptic_normal[1] * second_y) / ecliptic_normal[2]

            third_x,third_y,third_z = sphere_to_cart_heeq(120.0, np.deg2rad(90.0), np.deg2rad(earth_coord.lon.value))

            camera_positions = [ [(first_x,first_y,first_z),(13.0,0.0,0.0),(0.0,0.0,1.0)], 
                                [(second_x,second_y,second_z),(0.0,0.0,0.0),(0.0,0.0,1.0)], 
                                [(third_x,third_y,third_z),(0.0,0.0,0.0),(-1.0,0.0,0.0)]]

            for idx_plot in range(0,3):
                plotter.subplot(idx_plot)
        
                for i in range(1,25):
                    x_circle,y_circle = make_circle(i*10.0,0.0, 0.0,100 )
                    z_circle = - ( ecliptic_normal[0] * x_circle +  ecliptic_normal[1] * y_circle) / ecliptic_normal[2]
                    circle = pv.StructuredGrid(x_circle, y_circle, z_circle )
                    plotter.add_mesh(circle, color=color_circles, show_edges=True)
                    if idx_plot==2 :
                        tip = (-i*10.0 +2.0, 0, 0)
                        label = pv.Label(str(i*10.0)+" Rs", position=tip,size=18)
                        plotter.add_actor(label)

                x_axis_propag, y_axis_propag, z_axis_propag = sphere_to_cart_heeq(edge_distance, np.deg2rad(lat), np.deg2rad(lon))

                arrow_cme_propagation = pv.Arrow(
                    start=(0.0,0.0,0.0), 
                    direction=(x_axis_propag, y_axis_propag, z_axis_propag), 
                    scale=30.0,
                    tip_length=0.05,  
                    tip_radius=0.03,
                    shaft_radius=0.01 
                )

                plotter.add_mesh(arrow_cme_propagation, color=color_lemniscate, show_edges=False)

                if plot_stereo:
                    arrow_stereo = pv.Arrow(
                        start=(0.0,0.0,0.0), 
                        direction=(stereo_x_cart, stereo_y_cart, stereo_z_cart), 
                        scale=30.0,
                        tip_length=0.05,    
                        tip_radius=0.03,   
                        shaft_radius=0.01 
                    )


                arrow_normal = pv.Arrow(
                    start=(0.0,0.0,0.0), 
                    direction=(0.0,0.0,1.0), 
                    scale=30.0,
                    tip_length=0.05,  
                    tip_radius=0.03,  
                    shaft_radius=0.01  
                )

                plotter.add_mesh(arrow_normal, color=geosphere_yellow, show_edges=False)


                arrow_earth = pv.Arrow(
                    start=(0.0,0.0,0.0), 
                    direction=(ex_cart, ey_cart, ez_cart), 
                    scale=30.0,
                    tip_length=0.05,  
                    tip_radius=0.03, 
                    shaft_radius=0.01 
                )

                if plot_stereo:
                    stereo_pos = np.array([stereo_x_cart,stereo_y_cart,stereo_z_cart])

                    dist_stereo = np.dot(stereo_pos, ecliptic_normal)
                    r_stereo = np.linalg.norm(stereo_pos)
                    lat_stereo = np.rad2deg(np.arcsin(dist_stereo / r_stereo))

                if idx_plot==2 or idx_plot==1:
                    plotter.add_mesh(arrow_earth, color=color_circles, show_edges=False, opacity=0.5)
                    tip = (ex_cart+5.0, ey_cart, ez_cart)
                    label = pv.Label("To Earth", position=tip,size=17)
                    plotter.add_actor(label)

                    if plot_stereo:
                        print(f"Calculated STEREO A HEE Latitude: {lat_stereo:.3f} degrees for ",stereo_x_cart)

                        plotter.add_mesh(arrow_stereo, color='red', show_edges=False)
                        tip = (stereo_x_cart+5.0, stereo_y_cart, stereo_z_cart)
                        label = pv.Label("To StereoA", position=tip,size=17)
                        plotter.add_actor(label)


                plotter.add_mesh(Sun, color=geosphere_yellow, show_edges=False)
                plotter.add_mesh(Earth, color=color_circles, show_edges=False)
                plotter.add_mesh(lemniscate_mesh.extract_surface(), color=color_lemniscate,opacity=0.20, show_edges=True)

                if plot_stereo:
                    plotter.add_mesh(sta, color='red', show_edges=False)

                if len(radial_distance_intersection)>0 and lon_farenough.shape[0]>0 and len(intersection2.points)>0:

                    plotter.add_mesh(intersection, color=color_intersection_ecliptic, line_width=6)
                    plotter.add_mesh(intersection2, color=color_ellipse, line_width=8)
                    plotter.add_mesh(new_apex2, color=color_ellipse, show_edges=False)

                    if (idx_plot==2 or idx_plot==1):
                        plotter.add_mesh(arrow_limit_cme_1, color='black',opacity=1, show_edges=False)
                        plotter.add_mesh(arrow_limit_cme_2, color='black',opacity=1, show_edges=False)


                plotter.camera.position = camera_positions[idx_plot][0]
                plotter.camera.focal_point = camera_positions[idx_plot][1]
                plotter.camera.up = camera_positions[idx_plot][2]            

            if not os.path.exists('images'):
                os.makedirs('images')

            chosen_file = 'img2025-03-13T22:46Z-lon: -4.0(-3.7)-lat:26.0-width:74.0(33.8).pdf'
            given_file_name = 'img'+time_str+'-lon: '+str(lon)+'('+format(float(apex_long),".1f")+')'+'-lat:'+str(lat)+'-width:'+str(angular_width)+'('+format(float(max_angle*2.0),".1f")+').pdf'

            if given_file_name == chosen_file:
                plotter.save_graphic('../paper_plots/img'+time_str+'-lon: '+str(lon)+'('+format(float(apex_long),".1f")+')'+'-lat:'+str(lat)+'-width:'+str(angular_width)+'('+format(float(max_angle*2.0),".1f")+').pdf',raster=False)

            plotter.save_graphic('images/'+given_file_name,raster=False)
            plotter.close()

    if len(radial_distance_intersection)>0 and lon_farenough.shape[0]>0:
        return radial_closest_to_mean, max_angle, apex_long
    else:
        return None, None, None
    
def project_to_hi1a_frame(xyz_rsun, sta_coord, earth_coord):
    """
    Project 3D HEEQ points into HI-1A's view, in degrees.

    Returns (u, v): u along the ecliptic towards Earth, v perpendicular to it.
    """
    r, lat, lon = cart_heeq_to_sphere(xyz_rsun[0].ravel(), xyz_rsun[1].ravel(), xyz_rsun[2].ravel())

    pts = SkyCoord(np.rad2deg(lon) * u.deg, np.rad2deg(lat) * u.deg, r * u.solRad,
                   frame=HeliographicStonyhurst(obstime=sta_coord.obstime))

    hpc = pts.transform_to(Helioprojective(observer=sta_coord, obstime=sta_coord.obstime))
    tx = hpc.Tx.to_value(u.deg)
    ty = hpc.Ty.to_value(u.deg)

    earth_hpc = SkyCoord(earth_coord).transform_to(
        Helioprojective(observer=sta_coord, obstime=sta_coord.obstime))
    psi = np.arctan2(earth_hpc.Ty.to_value(u.deg), earth_hpc.Tx.to_value(u.deg))

    return (tx * np.cos(psi) + ty * np.sin(psi),
            -tx * np.sin(psi) + ty * np.cos(psi))


def _in_hi1a_fov_3d(xyz_rsun, sta_coord, earth_coord, margin_deg=0.0):
    """
    Mask of the HEEQ points `xyz_rsun` that fall inside HI-1A's FOV, as (mask, u, v).

    A CME can engulf the FOV with no surface point inside it; `hi1a_fov_reached` covers that.
    """
    u_ax, v_ax = project_to_hi1a_frame(xyz_rsun, sta_coord, earth_coord)

    mask = ((u_ax >= HI1A_ELON_MIN - margin_deg) & (u_ax <= HI1A_ELON_MAX + margin_deg) &
            (np.abs(v_ax) <= HI1A_FOV_HALFWIDTH + margin_deg))
    return mask, u_ax, v_ax


def hi1a_fov_reached(xyz_rsun, sta_coord, earth_coord, margin_deg=0.0):
    """True if the CME overlaps HI-1A's FOV, either partially or by covering it entirely."""
    mask, u_ax, v_ax = _in_hi1a_fov_3d(xyz_rsun, sta_coord, earth_coord, margin_deg)
    if mask.any():
        return True

    # the projection of a convex body is convex, so a CME larger than the FOV shows up as
    # the FOV corners falling inside the projected outline rather than the other way round
    points = np.column_stack([u_ax, v_ax])
    if len(points) < 3:
        return False
    try:
        hull = ConvexHull(points)
    except Exception:
        return False
    corners = np.array([[HI1A_ELON_MIN, -HI1A_FOV_HALFWIDTH], [HI1A_ELON_MIN, HI1A_FOV_HALFWIDTH],
                        [HI1A_ELON_MAX, HI1A_FOV_HALFWIDTH], [HI1A_ELON_MAX, -HI1A_FOV_HALFWIDTH]])
    return bool(Path(points[hull.vertices]).contains_points(corners).any())


def hi1a_pa_elongation(xyz_rsun, sta_coord):
    """
    Position angle (from solar north, counterclockwise, on (-180, 180]) and elongation of HEEQ
    points as seen from STEREO-A, in degrees.

    Not derivable from `project_to_hi1a_frame`, whose (u, v) is a planar approximation in
    Cartesian offsets, not a polar angle.
    """
    r, lat, lon = cart_heeq_to_sphere(xyz_rsun[0].ravel(), xyz_rsun[1].ravel(), xyz_rsun[2].ravel())

    pts = SkyCoord(np.rad2deg(lon) * u.deg, np.rad2deg(lat) * u.deg, r * u.solRad,
                   frame=HeliographicStonyhurst(obstime=sta_coord.obstime))

    hpc = pts.transform_to(Helioprojective(observer=sta_coord, obstime=sta_coord.obstime))
    tx = hpc.Tx.to_value(u.rad)
    ty = hpc.Ty.to_value(u.rad)

    position_angle = np.arctan2(-np.cos(ty) * np.sin(tx), np.sin(ty))
    elongation = np.arctan2(np.sqrt((np.cos(ty) ** 2) * (np.sin(tx) ** 2) + np.sin(ty) ** 2),
                            np.cos(ty) * np.cos(tx))

    return np.rad2deg(position_angle), np.rad2deg(elongation)


def circular_extent(angles_deg):
    """
    Smallest arc containing `angles_deg`, as (start, width) in degrees with width in [0, 360).

    The complement of the largest gap between neighbours, since max - min is ~360 deg for any set
    straddling the +-180 branch cut.
    """
    angles = np.sort(np.mod(np.asarray(angles_deg, dtype=float).ravel(), 360.0))

    if len(angles) == 0:
        return None, 0.0
    if len(angles) == 1:
        return float(angles[0]), 0.0

    gaps = np.diff(angles)
    wrap_gap = angles[0] + 360.0 - angles[-1]

    largest = np.argmax(gaps)
    if wrap_gap >= gaps[largest]:
        return float(angles[0]), float(angles[-1] - angles[0])

    return float(angles[largest + 1]), float(360.0 - gaps[largest])


def circular_overlap(extent_a, extent_b):
    """Overlap in degrees of two arcs given as (start, width)."""
    start_a, width_a = extent_a
    start_b, width_b = extent_b

    if start_a is None or start_b is None or width_a <= 0 or width_b <= 0:
        return 0.0

    # measure b's start from a's, so a spans [0, width_a] and only b can wrap
    offset = np.mod(start_b - start_a, 360.0)

    overlap = max(0.0, min(width_a, offset + width_b) - offset)
    overlap += max(0.0, min(width_a, offset + width_b - 360.0))

    return float(min(overlap, min(width_a, width_b)))


class HI1AFront(NamedTuple):
    """Position angle arc a CME covers in HI-1A's field, with its leading edge per PA bin."""
    pa_start: float           # degrees in [0, 360), or None when nothing is in the field
    pa_width: float           # degrees
    leading_edge: np.ndarray  # float32, N_PA_BINS, NaN in bins the CME does not cover


def leading_edge_profile(position_angle, elongation, pa_bin_deg=PA_BIN_DEG):
    """
    Largest elongation per position angle bin, as a float32 array indexed by
    floor(PA mod 360 / pa_bin_deg), NaN where the body has no points.

    The maximum traces the outer edge of the projected outline, which is the front STRUDL
    annotates. Pass only in-field points; a front crossing a field corner can legitimately read
    up to ~26.2 deg, past HI1A_ELON_MAX.
    """
    n_bins = int(round(360.0 / pa_bin_deg))

    # -inf rather than NaN as the seed: np.maximum(nan, x) is NaN, which would poison every bin
    profile = np.full(n_bins, -np.inf, dtype=np.float64)

    position_angle = np.asarray(position_angle, dtype=float).ravel()
    if position_angle.size:
        # hi1a_pa_elongation returns PA on (-180, 180] while circular_extent starts in
        # [0, 360), so the bins only line up with the arcs once the angles are wrapped
        idx = np.minimum((np.mod(position_angle, 360.0) / pa_bin_deg).astype(int), n_bins - 1)
        np.maximum.at(profile, idx, np.asarray(elongation, dtype=float).ravel())

    profile[np.isneginf(profile)] = np.nan

    return profile.astype(np.float32)


def leading_edge_separation(profile_a, profile_b):
    """
    Median |elon_A - elon_B| over the PA bins both leading-edge profiles cover, in degrees.

    Returns (separation, n_shared_bins, elon_a, elon_b), with each CME's own median front
    elongation over those bins so saturated fronts at the field edge can be told apart; NaN when
    no bin is shared. The median, not the minimum, since crossing fronts drive the minimum to ~0
    and it then says nothing about whether STRUDL would merge them.
    """
    profile_a = np.asarray(profile_a, dtype=np.float64)
    profile_b = np.asarray(profile_b, dtype=np.float64)

    shared = np.isfinite(profile_a) & np.isfinite(profile_b)
    n_shared = int(shared.sum())

    if n_shared == 0:
        return np.nan, 0, np.nan, np.nan

    a = profile_a[shared]
    b = profile_b[shared]

    return (float(np.median(np.abs(a - b))), n_shared, float(np.median(a)), float(np.median(b)))


def cme_front_hi1a(cme, apex_distance, sta_coord, earth_coord, margin_deg=0.0,
                   resolution=40, pa_bin_deg=PA_BIN_DEG):
    """
    The in-field part of the CME as seen by HI-1A, as an `HI1AFront`.

    PA extent and leading edge are taken over the surface points inside the FOV. A CME engulfing
    the field gets the field's own PA extent; one with nothing in the field gets (None, 0.0) and
    an all-NaN profile.
    """
    xyz = donki_lemniscate(cme, apex_distance, resolution)

    n_bins = int(round(360.0 / pa_bin_deg))

    inside, _, _ = _in_hi1a_fov_3d(xyz, sta_coord, earth_coord, margin_deg=margin_deg)
    position_angle, elongation = hi1a_pa_elongation(xyz, sta_coord)

    if inside.any():
        start, width = circular_extent(position_angle[inside])
        return HI1AFront(start, width,
                         leading_edge_profile(position_angle[inside], elongation[inside],
                                              pa_bin_deg=pa_bin_deg))

    if hi1a_fov_reached(xyz, sta_coord, earth_coord, margin_deg=margin_deg):
        # the front is past the outer edge at every PA; filling with HI1A_ELON_MAX rather than
        # NaN keeps such pairs in the comparison, where two engulfing CMEs separate by zero
        start, width = hi1a_fov_pa_extent(sta_coord, earth_coord)
        profile = np.full(n_bins, np.nan, dtype=np.float32)
        first_bin = int(np.mod(start, 360.0) / pa_bin_deg)
        span = min(int(np.ceil(width / pa_bin_deg)) + 1, n_bins)
        profile[np.mod(np.arange(first_bin, first_bin + span), n_bins)] = HI1A_ELON_MAX
        return HI1AFront(start, width, profile)

    return HI1AFront(None, 0.0, np.full(n_bins, np.nan, dtype=np.float32))


def hi1a_fov_pa_extent(sta_coord, earth_coord):
    """PA extent of HI-1A's FOV as (start, width) in degrees, from its corners rotated out of the (u, v) frame."""
    earth_hpc = SkyCoord(earth_coord).transform_to(
        Helioprojective(observer=sta_coord, obstime=sta_coord.obstime))
    psi = np.arctan2(earth_hpc.Ty.to_value(u.deg), earth_hpc.Tx.to_value(u.deg))

    corners_u = np.array([HI1A_ELON_MIN, HI1A_ELON_MIN, HI1A_ELON_MAX, HI1A_ELON_MAX])
    corners_v = np.array([-HI1A_FOV_HALFWIDTH, HI1A_FOV_HALFWIDTH,
                          HI1A_FOV_HALFWIDTH, -HI1A_FOV_HALFWIDTH])

    tx = corners_u * np.cos(psi) - corners_v * np.sin(psi)
    ty = corners_u * np.sin(psi) + corners_v * np.cos(psi)

    tx_rad, ty_rad = np.deg2rad(tx), np.deg2rad(ty)
    position_angle = np.rad2deg(np.arctan2(-np.cos(ty_rad) * np.sin(tx_rad), np.sin(ty_rad)))

    return circular_extent(position_angle)


def cme_trajectory_extrapolate(cme, min_extrapolate_rsun=MIN_EXTRAPOLATE_RSUN):
    """
    Back-extrapolate the CME at constant speed to its DONKI start time, as (time, radius in Rsun).

    Falls back to (time21_5, 21.5) without a usable start time, and stops at
    `min_extrapolate_rsun` if the start would lie below it.
    """
    t21_5 = Time(cme["time21_5"].replace("Z", ""))
    speed = cme["speed"]

    start = cme.get("associatedCMEstartTime")
    if start is None or str(start) in ("NaT", "nan", "None", "null"):
        return t21_5, 21.5

    t_start = Time(str(start).replace("Z", ""))

    if t_start >= t21_5:
        return t21_5, 21.5

    r_start = 21.5 - speed * (t21_5 - t_start).to_value(u.s) / RSUN_KM

    if r_start < min_extrapolate_rsun:
        return t21_5 - ((21.5 - min_extrapolate_rsun) * RSUN_KM / speed) * u.s, min_extrapolate_rsun

    return t_start, r_start


def hi1a_fov_entry_time(cme, time_grid, sta_coords_grid, earth_coords_grid,
                        max_age_days=3.0, margin_deg=0.0, resolution=40,
                        speed_offset=0.0, extrapol=None):
    """
    First (time, apex distance) in `time_grid` up to time21_5 + `max_age_days` at which the DONKI
    lemniscate reaches HI-1A's FOV, or (None, None).
    """
    if any(cme.get(k) is None for k in ("time21_5", "longitude", "latitude", "halfAngle", "speed")):
        return None, None
    if not 0 < cme["halfAngle"] < 90:
        return None, None

    speed = cme["speed"] + speed_offset
    if speed <= 0:
        return None, None

    t0 = Time(cme["time21_5"].replace("Z", ""))
    t_extrapol, r_extrapol = cme_trajectory_extrapolate(cme) if extrapol is None else extrapol

    mask = (time_grid >= t_extrapol) & (time_grid <= t0 + max_age_days * u.day)
    if not np.any(mask):
        return None, None

    for t, sta, earth in zip(time_grid[mask], sta_coords_grid[mask], earth_coords_grid[mask]):
        R = r_extrapol + speed * (t - t_extrapol).to_value(u.s) / RSUN_KM
        if R <= 1.0:
            continue

        if hi1a_fov_reached(donki_lemniscate(cme, R, resolution), sta, earth, margin_deg=margin_deg):
            return t, R

    return None, None


def hi1a_fov_entry_window(cme, time_grid, sta_coords_grid, earth_coords_grid,
                          max_age_days=3.0, window_max_age_days=5.0,
                          speed_delta=SPEED_DELTA_KMS, margin_deg=0.0, resolution=40):
    """
    HI-1A entry at the nominal speed and at +-speed_delta/2, as
    (entry_time, entry_distance, early_time, late_time).

    The fast variant is scanned to `max_age_days`, the nominal and slow ones to
    `window_max_age_days`. All None if the fast or nominal variant never enters; `late_time` is
    None if only the slow one does not.
    """
    if any(cme.get(k) is None for k in ("time21_5", "longitude", "latitude", "halfAngle", "speed")):
        return None, None, None, None

    extrapol = cme_trajectory_extrapolate(cme)
    half = speed_delta / 2

    def entry_at(speed_offset, horizon):
        return hi1a_fov_entry_time(cme, time_grid, sta_coords_grid, earth_coords_grid,
                                   max_age_days=horizon, margin_deg=margin_deg,
                                   resolution=resolution, speed_offset=speed_offset,
                                   extrapol=extrapol)

    early_time, _ = entry_at(half, max_age_days)
    if early_time is None:
        return None, None, None, None

    entry_time, entry_distance = entry_at(0.0, window_max_age_days)
    if entry_time is None:
        return None, None, None, None

    late_time, _ = entry_at(-half, window_max_age_days)

    early_time = min(early_time, entry_time)
    if late_time is not None:
        late_time = max(late_time, entry_time)

    return entry_time, entry_distance, early_time, late_time


def hi1a_fov_exit_time(cme, time_grid, sta_coords_grid, entry_time, transit_cap_hours,
                       margin_deg=0.0, extrapol=None):
    """
    Last (time, apex distance) in `time_grid` at which the CME apex is still inside HI-1A's FOV.

    Scans the nominal trajectory from `entry_time` until the apex elongation passes
    HI1A_ELON_MAX. The apex is used, although entry uses the whole lemniscate, because a wide
    CME's flank keeps projecting into the FOV long after its front has passed; it also matches
    the leading-edge HELCATS tracks behind `transit_cap_hours`. Elongation comes from the 3D
    geometry, since the u component of `project_to_hi1a_frame` misses out-of-ecliptic offsets.

    The scan stops at `entry_time + transit_cap_hours`, which bounds CMEs heading along the
    Sun-spacecraft line whose apex never leaves the field. A CME that entered by its flank with
    the apex already outside exits at `entry_time`.
    """
    if entry_time is None:
        return None, None
    if any(cme.get(k) is None for k in ("time21_5", "longitude", "latitude", "halfAngle", "speed")):
        return None, None
    if not 0 < cme["halfAngle"] < 90:
        return None, None

    speed = cme["speed"]
    if speed <= 0:
        return None, None

    t_extrapol, r_extrapol = cme_trajectory_extrapolate(cme) if extrapol is None else extrapol

    mask = (time_grid >= entry_time) & (time_grid <= entry_time + transit_cap_hours * u.hour)
    if not np.any(mask):
        return None, None

    times = time_grid[mask]

    spacecraft = SkyCoord(sta_coords_grid[mask]).transform_to(HeliographicStonyhurst())
    spacecraft_xyz = np.stack(sphere_to_cart_heeq(spacecraft.radius.to_value(u.solRad),
                                                  spacecraft.lat.to_value(u.rad),
                                                  spacecraft.lon.to_value(u.rad)), axis=-1)

    apex_direction = np.array(sphere_to_cart_heeq(1.0, np.deg2rad(cme["latitude"]),
                                                  np.deg2rad(cme["longitude"])))
    apex_distance = r_extrapol + speed * (times - t_extrapol).to_value(u.s) / RSUN_KM
    apex_xyz = apex_distance[:, None] * apex_direction[None, :]

    to_apex = apex_xyz - spacecraft_xyz
    to_sun = -spacecraft_xyz
    cos_elongation = ((to_apex * to_sun).sum(axis=1)
                      / (np.linalg.norm(to_apex, axis=1) * np.linalg.norm(to_sun, axis=1)))
    elongation = np.rad2deg(np.arccos(np.clip(cos_elongation, -1.0, 1.0)))

    inside = (apex_distance > 1.0) & (elongation <= HI1A_ELON_MAX + margin_deg)

    if not inside[0]:
        return times[0], float(apex_distance[0])

    outside = np.flatnonzero(~inside)
    last = outside[0] - 1 if len(outside) else len(inside) - 1

    return times[last], float(apex_distance[last])


def read_helcats_transit_times(helcats_catalogue_path, helcats_profile_dir, sc='A',
                               elon_max=HI1A_ELON_MAX):
    """
    HI-1 transit time in hours for each HELCATS WP3 track, added as 'transitHours'.

    The transit runs from the first sample to the interpolated crossing of `elon_max`. The first
    sample stands in for entry because only 4.6 % of tracks start at or below HI1A_ELON_MIN, so
    the transit is slightly underestimated. NaN for the 24 % of tracks that stop before
    `elon_max`: tracking ended, not the transit.
    """
    with open(helcats_catalogue_path) as catalogue_file:
        catalogue = json.load(catalogue_file)

    helcats_df = pd.DataFrame(catalogue['data'], columns=catalogue['columns'])

    if sc is not None:
        helcats_df = helcats_df[helcats_df['SC'] == sc].copy()

    pa_fit = pd.to_numeric(helcats_df['PA-fit [deg]'], errors='coerce')

    # a CME can have profiles at several PAs; the fitted one matches the catalogue's phi and speed
    profiles_by_id = {}
    for file_name in sorted(os.listdir(helcats_profile_dir)):
        profiles_by_id.setdefault(file_name.split('_PA')[0], []).append(file_name)

    transit_hours = []
    for cme_id, pa in zip(helcats_df['ID'], pa_fit):
        file_names = profiles_by_id.get(cme_id)
        if not file_names:
            transit_hours.append(np.nan)
            continue

        file_name = sorted(file_names)[0]
        if np.isfinite(pa):
            at_fit_pa = [name for name in file_names
                         if name.endswith('_PA%03d.dat' % int(round(pa)))]
            if at_fit_pa:
                file_name = at_fit_pa[0]

        with open(os.path.join(helcats_profile_dir, file_name)) as profile_file:
            columns = [line.split() for line in profile_file if line.strip()]

        # a handful of the profile files are empty
        if not columns:
            transit_hours.append(np.nan)
            continue

        times = pd.to_datetime([column[1] for column in columns])
        times = times.values.astype('datetime64[s]').astype(np.int64) / 3600.0
        elongations = np.array([float(column[2]) for column in columns])

        order = np.argsort(times)
        times, elongations = times[order], elongations[order]

        above = np.where(elongations >= elon_max)[0]
        if len(above) == 0:
            transit_hours.append(np.nan)
            continue

        first = above[0]
        if first == 0:
            transit_hours.append(0.0)
            continue

        fraction = ((elon_max - elongations[first - 1])
                    / (elongations[first] - elongations[first - 1]))
        crossing = times[first - 1] + fraction * (times[first] - times[first - 1])
        transit_hours.append(crossing - times[0])

    helcats_df['transitHours'] = transit_hours

    return helcats_df


def hi1a_transit_time_cap(helcats_catalogue_path, helcats_profile_dir, sc='A', percentile=95.0):
    """
    The `percentile`-th percentile of HELCATS WP3 HI-1 transit times, in hours.

    Bounds the exit of CMEs whose apex never leaves the FOV (110 of the 741 visible DONKI CMEs
    have phi > 140 deg) with a measurement. Over the full STEREO-A catalogue: 47.7 h at the 95th
    percentile (bootstrap 95 % CI 46.3-49.3 h) from 1309 usable tracks, median 28.8 h.

    One global value, because per-phi-bin 95th percentiles only range 40-46 h, and the bins where
    the cap matters (phi > 140 or < 10 deg) hold one usable HELCATS transit between them.
    """
    helcats_df = read_helcats_transit_times(helcats_catalogue_path, helcats_profile_dir, sc=sc)

    transits = helcats_df['transitHours'].dropna()
    transits = transits[transits > 0]

    if transits.empty:
        raise ValueError(f"no usable HELCATS transit times found in {helcats_profile_dir}")

    return float(np.percentile(transits, percentile))


def convert_strudl_output_start_time_only(sc='A', strudl_dict=None):
    """First HI frame time of each STRUDL track, as a DataFrame of track_key, track_no, first_hi_time, sc."""

    strudl_times = [[key, 'strudl', strudl_dict[key]['times'][0], sc] for key in strudl_dict.keys()]
    track_df = pd.DataFrame(strudl_times, columns=['track_key', 'track_no', 'first_hi_time', 'sc'])

    return track_df

def fpf_elongation(seconds_since_start, phi, speed, launch_offset, observer_distance_au):
    """
    Fixed-Phi time-elongation profile: a point moving radially at constant speed in a fixed
    direction (Rouillard et al., 2008).

    `phi` is the angle between the observer-Sun line and the propagation direction in radians,
    `speed` is in AU/s, `launch_offset` and `seconds_since_start` are seconds relative to the
    first track point, and the returned elongation is in radians.
    """

    travel_time = seconds_since_start - launch_offset

    return np.arctan((speed * travel_time * np.sin(phi)) /
                     (observer_distance_au - speed * travel_time * np.cos(phi)))


def fit_fpf_track(track_times, track_elongations, observer_distance_au, min_points=4):
    """
    Unconstrained Fixed-Phi fit of one STRUDL time-elongation track.

    Returns a dict with phi_deg, speed_kms, launch_time, rms_deg, on_bound, n_points and
    converged; everything but n_points and converged is None when the fit does not converge.
    """

    empty = {'phi_deg': None, 'speed_kms': None, 'launch_time': None, 'rms_deg': None,
             'on_bound': None, 'n_points': len(track_times), 'converged': False}

    if len(track_times) < min_points:
        return empty

    times = pd.to_datetime(pd.Series(list(track_times)))
    seconds = (times - times.iloc[0]).dt.total_seconds().to_numpy()
    elongations_rad = np.deg2rad(np.asarray(track_elongations, dtype=float))

    if not np.all(np.isfinite(seconds)) or not np.all(np.isfinite(elongations_rad)):
        return empty

    au_km = const.au.to_value('km')
    initial = [np.deg2rad(60.), 500. / au_km, -20. * 3600.]
    lower = [0., 200. / au_km, -20. * 3600.]
    upper = [np.pi, 4000. / au_km, 0.]

    try:
        params, _ = curve_fit(
            lambda x, phi, speed, launch_offset: fpf_elongation(x, phi, speed, launch_offset,
                                                                observer_distance_au),
            seconds, elongations_rad, p0=initial, bounds=(lower, upper), maxfev=20000)
    except (RuntimeError, ValueError):
        return empty

    phi, speed, launch_offset = params
    residuals = fpf_elongation(seconds, phi, speed, launch_offset, observer_distance_au) - elongations_rad

    # relative tolerance on the speed bounds, absolute on the angles and the launch offset,
    # since those are bounded at values whose scale does not vary
    on_bound = bool(phi < np.deg2rad(0.5) or phi > np.pi - np.deg2rad(0.5)
                    or speed < lower[1] * 1.001 or speed > upper[1] * 0.999
                    or launch_offset < lower[2] + 60. or launch_offset > upper[2] - 60.)

    return {'phi_deg': float(np.rad2deg(phi)),
            'speed_kms': float(speed * au_km),
            'launch_time': times.iloc[0] + pd.Timedelta(seconds=float(launch_offset)),
            'rms_deg': float(np.rad2deg(np.sqrt(np.mean(residuals ** 2)))),
            'on_bound': on_bound,
            'n_points': len(track_times),
            'converged': True}


def add_fpf_fits(df_pred, strudl_track_dictionary, sta_radii_au, identifier_predicted='track_key'):
    """Add Fixed-Phi fit columns ('fpf_*') to `df_pred` for every STRUDL track it lists."""

    fits = []
    for track_key in df_pred[identifier_predicted]:
        track = strudl_track_dictionary.get(track_key)
        if track is None or track_key not in sta_radii_au:
            fits.append({'phi_deg': None, 'speed_kms': None, 'launch_time': None, 'rms_deg': None,
                         'on_bound': None, 'n_points': 0, 'converged': False, 'central_pa': None})
            continue

        fit = fit_fpf_track(track['time'], track['elongation'], sta_radii_au[track_key])
        fit['central_pa'] = track['pa'][0] if len(track['pa']) > 0 else None
        fits.append(fit)

    df_pred['fpf_launch_time'] = pd.to_datetime([fit['launch_time'] for fit in fits])
    df_pred['fpf_phi_deg'] = [fit['phi_deg'] for fit in fits]
    df_pred['fpf_speed_kms'] = [fit['speed_kms'] for fit in fits]
    df_pred['fpf_rms_deg'] = [fit['rms_deg'] for fit in fits]
    df_pred['fpf_on_bound'] = [fit['on_bound'] for fit in fits]
    df_pred['fpf_n_points'] = [fit['n_points'] for fit in fits]
    df_pred['fpf_central_pa'] = [fit['central_pa'] for fit in fits]

    converged = sum(fit['converged'] for fit in fits)
    on_bound = sum(bool(fit['on_bound']) for fit in fits)
    print(f"Fixed-Phi fits: {converged}/{len(fits)} converged, {on_bound} against a parameter bound")

    return df_pred


def match_cmes(predicted_cmes, ground_truth_cmes, match_key_ground_truth='associatedCMEstartTime', match_key_predicted='predicted_launch_time', identifier_ground_truth='associatedCMEID', identifier_predicted='track_key', threshold=60*12, window_bounds_ground_truth=None, pad_minutes=0.0):
    """
    One-to-one matching of predicted to ground-truth CMEs by time (Hungarian algorithm).

    The cost is |predicted - ground truth| in minutes. A pairing is admissible within
    `threshold` minutes, or, when `window_bounds_ground_truth` names an (early, late) column pair,
    inside that per-event window widened by `pad_minutes` on each side. Pairings with a missing
    time are never admissible.

    Returns
    -------
    tuple
        (matches, matched_pred, matched_gt). `matches` maps each matched predicted id to its
        `gt_match`, `pred_time`, `gt_time`, `time_diff_min` and `gt_window_min`.
    """

    pred_ids   = predicted_cmes[identifier_predicted].to_numpy()
    pred_times = predicted_cmes[match_key_predicted].values
    gt_ids     = ground_truth_cmes[identifier_ground_truth].to_numpy()
    gt_times   = ground_truth_cmes[match_key_ground_truth].values

    if not np.issubdtype(pred_times.dtype, np.datetime64):
        pred_times = pd.to_datetime(pred_times)
    if not np.issubdtype(gt_times.dtype, np.datetime64):
        gt_times   = pd.to_datetime(gt_times)

    diffs = np.abs(pred_times[:, None] - gt_times[None, :])
    cost_matrix = diffs.astype('timedelta64[m]').astype(float)

    # a NaT on either side casts to a large negative sentinel rather than to NaN, so np.isnan
    # does not see it and the threshold test below would read it as the cheapest pairing there
    # is -- i.e. an event with no time would be matched in preference to one that fits
    missing_time = pd.isna(pred_times)[:, None] | pd.isna(gt_times)[None, :]

    if window_bounds_ground_truth is None:
        outside = cost_matrix > threshold
        window_minutes = None
    else:
        early_column, late_column = window_bounds_ground_truth
        early = np.asarray(pd.to_datetime(ground_truth_cmes[early_column].values))
        late = np.asarray(pd.to_datetime(ground_truth_cmes[late_column].values))
        pad = pd.Timedelta(minutes=pad_minutes).to_timedelta64()

        # the window covers the speed uncertainty; the pad covers DONKI's image cadence and the
        # time a front needs to grow bright enough for STRUDL
        outside = ((pred_times[:, None] < early[None, :] - pad) |
                   (pred_times[:, None] > late[None, :] + pad))
        missing_time = missing_time | pd.isna(early)[None, :] | pd.isna(late)[None, :]
        window_minutes = (late - early) / np.timedelta64(1, 'm')

    cost_matrix[np.logical_or.reduce([missing_time,
                                      outside,
                                      np.isnan(cost_matrix)])] = 1e10

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches, matched_pred, matched_gt = {}, set(), set()
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] == 1e10:
            continue
        matches[pred_ids[r]] = {
            "gt_match": gt_ids[c],
            "pred_time": pred_times[r],
            "gt_time": gt_times[c],
            "time_diff_min": cost_matrix[r, c],
            "gt_window_min": None if window_minutes is None else window_minutes[c]
        }
        matched_pred.add(pred_ids[r])
        matched_gt.add(gt_ids[c])

    return matches, matched_pred, matched_gt


def get_matching_cmes(df_pred, df_analyses, window_pad_minutes=40.0,
                      threshold_fpf=60*3, threshold_original=60*6,
                      criterion_column='couldBeInHI1AFov'):
    """
    Match STRUDL tracks to the HI-1A-visible DONKI CMEs under three criteria and write each onto
    `df_analyses`.

    1. 'HI-1A entry': STRUDL's first frame inside the predicted entry window of the plausible
       speeds, padded by `window_pad_minutes`. Writes 'associatedStrudlID' and friends.
    2. 'original': first frame within `threshold_original` minutes of time21_5.
    3. 'FPF launch': Fixed-Phi launch time within `threshold_fpf` minutes of the DONKI start time.
       Needs `df_pred` to have been through `add_fpf_fits`.
    """
    identifier_ground_truth = 'associatedActivityID'
    identifier_predicted = 'track_key'

    df_pred['first_hi_time'] = pd.to_datetime(df_pred['first_hi_time'], format='%Y-%m-%d %H:%M:%S')
    for time_column in ('predictedFirstHI1Atime', 'predictedFirstHI1AtimeEarly',
                        'predictedFirstHI1AtimeLate', 'time21_5', 'associatedCMEstartTime'):
        df_analyses[time_column] = pd.to_datetime(df_analyses[time_column].values,
                                                  format='%Y-%m-%dT%H:%MZ', utc=True)

    df_gt = df_analyses[df_analyses[criterion_column]]

    # a criterion states either 'window_gt' with the 'pad' that extends it, or a single
    # 'threshold', never both
    criteria = [
        {'name': 'HI-1A entry',
         'match_key_pred': 'first_hi_time',
         'match_key_gt': 'predictedFirstHI1Atime',
         'window_gt': ('predictedFirstHI1AtimeEarly', 'predictedFirstHI1AtimeLate'),
         'pad': window_pad_minutes,
         'id_column': 'associatedStrudlID',
         'time_column': 'strudlFirstHItime',
         'diff_column': 'timeDifferenceMinutes',
         'threshold_column': 'matchWindowMinutes'},

        {'name': 'original (time21_5)',
         'match_key_pred': 'first_hi_time',
         'match_key_gt': 'time21_5',
         'threshold': threshold_original,
         'id_column': 'associatedStrudlIDOriginal',
         'time_column': 'strudlFirstHItimeOriginal',
         'diff_column': 'timeDifferenceOriginalMinutes',
         'threshold_column': 'thresholdOriginalMinutes'},

        {'name': 'FPF launch',
         'match_key_pred': 'fpf_launch_time',
         'match_key_gt': 'associatedCMEstartTime',
         'threshold': threshold_fpf,
         'id_column': 'associatedStrudlIDFpf',
         'time_column': 'strudlFpfLaunchTime',
         'diff_column': 'timeDifferenceFpfMinutes',
         'threshold_column': 'thresholdFpfMinutes'},
    ]

    fpf_diagnostics = {'strudlFpfPhi': 'fpf_phi_deg', 'strudlFpfSpeed': 'fpf_speed_kms',
                       'strudlFpfRmsDeg': 'fpf_rms_deg', 'strudlFpfOnBound': 'fpf_on_bound',
                       'strudlFpfNPoints': 'fpf_n_points', 'strudlFpfCentralPA': 'fpf_central_pa'}

    for criterion in criteria:
        tolerance = ({'window_bounds_ground_truth': criterion['window_gt'],
                      'pad_minutes': criterion['pad']}
                     if criterion.get('window_gt')
                     else {'threshold': criterion['threshold']})

        matches, _, _ = match_cmes(df_pred,
                                    df_gt,
                                    match_key_ground_truth=criterion['match_key_gt'],
                                    match_key_predicted=criterion['match_key_pred'],
                                    identifier_ground_truth=identifier_ground_truth,
                                    identifier_predicted=identifier_predicted,
                                    **tolerance)

        is_fpf = criterion['match_key_pred'] == 'fpf_launch_time'
        fits = df_pred.set_index(identifier_predicted) if is_fpf else None

        for pred_id, match_info in matches.items():
            matching_row_analyses = df_analyses[identifier_ground_truth] == match_info['gt_match']

            df_analyses.loc[matching_row_analyses, criterion['id_column']] = pred_id
            df_analyses.loc[matching_row_analyses, criterion['time_column']] = np.datetime_as_string(match_info['pred_time'], unit='m', timezone='UTC')
            df_analyses.loc[matching_row_analyses, criterion['diff_column']] = match_info['time_diff_min']

            tolerance = (match_info['gt_window_min'] if criterion.get('window_gt')
                         else criterion['threshold'])
            
            df_analyses.loc[matching_row_analyses, criterion['threshold_column']] = tolerance

            if is_fpf:
                for out_column, fit_column in fpf_diagnostics.items():
                    df_analyses.loc[matching_row_analyses, out_column] = fits.loc[pred_id, fit_column]

        tolerance_label = (f"plausible-speed window +-{criterion['pad']:.0f} min"
                           if criterion.get('window_gt')
                           else f"threshold {criterion['threshold']} min")
        
        print(f"{criterion['name']} criterion: {len(matches)} matches, {tolerance_label}")

        if criterion.get('window_gt'):
            # without a slow-variant entry the window has no upper bound, so the CME cannot match
            no_window = df_gt[criterion['window_gt'][1]].isna().sum()
            if no_window:
                print(f"  {no_window} of {len(df_gt)} visible CMEs have no usable window "
                      f"(the slowest variant never entered the FOV) and were skipped here")

    # back to the string format they came in
    for time_column in ('predictedFirstHI1Atime', 'predictedFirstHI1AtimeEarly',
                        'predictedFirstHI1AtimeLate', 'time21_5', 'associatedCMEstartTime'):
        df_analyses[time_column] = df_analyses[time_column].apply(
            lambda x: None if pd.isna(x) else np.datetime_as_string(x.to_numpy(), unit='m', timezone='UTC'))

    return df_analyses


def hi1a_frame_times(fits_dir, day):
    """(DATE-OBS, DATE-END) of each HI-1A science frame on `day` (YYYYMMDD), cut to whole seconds as STRUDL's times are."""

    frame_times = []
    for file_path in sorted(glob.glob(os.path.join(fits_dir, day, '*_s4h1A.fts'))):
        header = fits.getheader(file_path)
        frame_times.append((datetime.datetime.strptime(header['DATE-OBS'][:19], '%Y-%m-%dT%H:%M:%S'),
                            datetime.datetime.strptime(header['DATE-END'][:19], '%Y-%m-%dT%H:%M:%S')))

    return frame_times


def get_helcats_tracks(helcats_profile_dir, fits_dir, timeframe, sc='A', elon_max=19.0):
    """
    HELCATS WP3 STEREO-`sc` tracks whose file date lies in `timeframe`, keyed like the STRUDL dictionary.

    Ports CME_ML's generate_helcats_gt_corrected and get_helcats_tracks. Each HELCATS time snaps to
    the HI-1 frame with the nearest DATE-OBS and takes that frame's DATE-END, so it can equal a
    STRUDL time exactly. Of a CME's repeated tracks, the one with the median start time is kept.
    Returns {helcats_id: {'times': [...], 'cme_front_wcs': [[pa, elon], ...]}}.
    """

    first_day, last_day = (datetime.datetime.strptime(t[:10], '%Y-%m-%d') for t in timeframe)

    frames_by_day = {}
    helcats_tracks = {}

    for file_name in sorted(os.listdir(helcats_profile_dir)):
        if not file_name.startswith(f'HCME_{sc}__'):
            continue

        file_day = datetime.datetime.strptime(file_name.split('_')[3], '%Y%m%d')
        if not first_day <= file_day <= last_day:
            continue

        with open(os.path.join(helcats_profile_dir, file_name)) as profile_file:
            rows = [line.split() for line in profile_file if line.strip()]

        frames = []
        for day in sorted({row[1][:10].replace('-', '') for row in rows}):
            if day not in frames_by_day:
                frames_by_day[day] = hi1a_frame_times(fits_dir, day)
            frames.extend(frames_by_day[day])
        frame_obs_times = np.array([frame[0] for frame in frames])

        tracks = defaultdict(list)
        for track_no, time_str, elon, pa, _ in rows:
            if float(elon) > elon_max:
                continue

            helcats_time = datetime.datetime.strptime(time_str, '%Y-%m-%dT%H:%M:%S.%f')
            time_obs, time_end = frames[np.argmin(np.abs(frame_obs_times - helcats_time))]
            tracks[track_no].append((time_obs, time_end, float(pa), float(elon)))

        if not tracks:
            continue

        for points in tracks.values():
            points.sort(key=lambda point: point[0])

        start_times = sorted(points[0][0] for points in tracks.values())
        median_start = start_times[len(start_times) // 2]
        chosen = next(points for points in tracks.values() if points[0][0] == median_start)

        helcats_tracks[file_name[:19]] = {'times': [point[1] for point in chosen],
                                          'cme_front_wcs': [[point[2], point[3]] for point in chosen]}

    return helcats_tracks


def match_helcats_strudl(helcats_tracks, strudl_dict, overlap_threshold=0.25, elon_threshold=4,
                         pa_halfwidth=2):
    """
    One-to-one matching of STRUDL to HELCATS tracks, ported from CME_ML's match_cmes_unique.

    A pair qualifies when its time ranges overlap by at least `overlap_threshold` of their joint
    span, and when over their common frames STRUDL's elongation within `pa_halfwidth` deg of the
    HELCATS PA differs from HELCATS by at most `elon_threshold` deg on average. Qualifying pairs
    cost start error + end error (hours) + mean elongation error (deg), minimised by
    linear_sum_assignment. Returns matches keyed by STRUDL ID, unmatched HELCATS and unmatched
    STRUDL IDs.
    """

    no_match_cost = 1e10

    strudl_ids = list(strudl_dict.keys())
    helcats_ids = list(helcats_tracks.keys())

    helcats_pas = {}
    for helcats_id in helcats_ids:
        pas = np.unique(np.array(helcats_tracks[helcats_id]['cme_front_wcs'])[:, 0])
        if len(pas) != 1:
            raise ValueError(f'HELCATS track {helcats_id} has several PAs: {pas}')
        helcats_pas[helcats_id] = pas[0]

    cost_matrix = np.full((len(strudl_ids), len(helcats_ids)), no_match_cost)
    match_info = {}

    for i, strudl_id in enumerate(strudl_ids):
        strudl_times = np.array(strudl_dict[strudl_id]['times'])
        strudl_start, strudl_end = strudl_times[0], strudl_times[-1]

        for j, helcats_id in enumerate(helcats_ids):
            helcats_times = np.array(helcats_tracks[helcats_id]['times'])
            helcats_start, helcats_end = helcats_times[0], helcats_times[-1]
            helcats_pa = helcats_pas[helcats_id]

            overlap = max(0, (min(strudl_end, helcats_end) - max(strudl_start, helcats_start)).total_seconds())
            total_duration = (max(strudl_end, helcats_end) - min(strudl_start, helcats_start)).total_seconds()
            overlap_fraction = overlap / total_duration if total_duration > 0 else 0

            if overlap_fraction < overlap_threshold:
                continue

            _, strudl_inds, helcats_inds = np.intersect1d(strudl_times, helcats_times, return_indices=True)

            if len(strudl_inds) == 0:
                continue

            elon_diff = []
            for si, hi in zip(strudl_inds, helcats_inds):
                front_pa, front_elon = strudl_dict[strudl_id]['cme_front_wcs'][si]
                at_pa = np.abs(front_pa - helcats_pa) <= pa_halfwidth
                elon_along_pa = np.nanmean(front_elon[at_pa])
                elon_diff.append(np.abs(elon_along_pa - helcats_tracks[helcats_id]['cme_front_wcs'][hi][1]))

            mean_elon_diff = np.nanmean(elon_diff)

            if np.isnan(mean_elon_diff) or mean_elon_diff > elon_threshold:
                continue

            start_err = abs((helcats_start - strudl_start).total_seconds()) / 3600
            end_err = abs((helcats_end - strudl_end).total_seconds()) / 3600
            total_err = start_err + end_err + mean_elon_diff

            cost_matrix[i, j] = total_err
            match_info[(i, j)] = {'helcatsID': helcats_id,
                                  'startErrorHours': float(start_err),
                                  'endErrorHours': float(end_err),
                                  'elongationErrorDeg': float(mean_elon_diff),
                                  'totalError': float(total_err)}

    matches = {}
    for r, c in zip(*linear_sum_assignment(cost_matrix)):
        if cost_matrix[r, c] == no_match_cost:
            continue
        matches[strudl_ids[r]] = match_info[(r, c)]

    matched_helcats = {match['helcatsID'] for match in matches.values()}
    unmatched_helcats = [helcats_id for helcats_id in helcats_ids if helcats_id not in matched_helcats]
    unmatched_strudl = [strudl_id for strudl_id in strudl_ids if strudl_id not in matches]

    return matches, unmatched_helcats, unmatched_strudl
