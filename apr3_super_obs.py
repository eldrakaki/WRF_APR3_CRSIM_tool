#In[]
import numpy as np
import xarray as xr
from sklearn.neighbors import BallTree
import os
from netCDF4 import Dataset
import wrf

# ================================================================
# USER SETTINGS
# ================================================================

WRF_DIR   = "D:\\ASKOS\\data\\MODEL\\DEFAULT"
# APR3_DIR  = "D:\\ASKOS\\data\\RADAR\\cpexcv-APR3_DC8_20220916_R0_figs\\cpexcv-APR3_DC8_20220916_R0"
# OUT_DIR    = "D:\\ASKOS\\data\\RADAR\\cpexcv-APR3_DC8_20220916_R0_figs\\cpexcv-APR3_DC8_20220916_R0_superobs_vertical_interp"
APR3_DIR  = "D:\\ASKOS\\data\\RADAR\\cpexcv-APR3_DC8_20220909_R0_figs\\cpexcv-APR3_DC8_20220909_R0"
OUT_DIR    = "D:\\ASKOS\\data\\RADAR\\cpexcv-APR3_DC8_20220909_R0_figs\\cpexcv-APR3_DC8_20220909_R0_superobs_vertical_interp"
if not os.path.exists(OUT_DIR):
    os.makedirs(OUT_DIR)

WRF_FILE   = "wrfout_d01_2022-09-09_01_00_00"
WRF_FILE = os.path.join(WRF_DIR, WRF_FILE)
RADAR_FILES= [f for f in os.listdir(APR3_DIR) if f.endswith("KUsKAsWn.nc") or f.endswith("KUsKAsWns.nc")]


DBZ_MIN = -35.0
MAX_MATCH_KM = 20.0
MIN_SAMPLES = 5
R_EARTH = 6371000.0

# ==================================================
# 1. READ WRF GRID + HEIGHT
# ==================================================

ds_wrf = xr.open_dataset(WRF_FILE)
wrf_nc = Dataset(WRF_FILE)
z_wrf = wrf.getvar(wrf_nc, "height", timeidx=0).values
wrf_nc.close()
lat_wrf = ds_wrf["XLAT"].values
lon_wrf = ds_wrf["XLONG"].values
ds_wrf.close()

if lat_wrf.ndim == 3:
    lat_wrf = lat_wrf[0]
    lon_wrf = lon_wrf[0]

nz, ny, nx = z_wrf.shape
nxy = ny * nx
total_possible_bins = nz * ny * nx

wrf_points = np.column_stack([lat_wrf.ravel(), lon_wrf.ravel()])
tree = BallTree(np.deg2rad(wrf_points), metric="haversine")
# ==================================================
# CREATE 3D LAT/LON GRIDS
# ==================================================

lat_3d = np.broadcast_to(lat_wrf, (nz, ny, nx))
lon_3d = np.broadcast_to(lon_wrf, (nz, ny, nx))

# ==================================================
# 2. READ RADAR
# ==================================================
for RADAR_FILE in RADAR_FILES:
    OUT_FILE   = RADAR_FILE.replace(".nc", "_superobs_vertical_interp.nc")
    RADAR_FILE = os.path.join(APR3_DIR, RADAR_FILE)
    OUT_FILE = os.path.join(OUT_DIR, OUT_FILE)

    ds = xr.open_dataset(RADAR_FILE)

    lat3 = ds["hires_lat3D"].values
    lon3 = ds["hires_lon3D"].values
    z3   = ds["hires_alt3D"].values
    dbz3 = ds["hires_z95n"].values
    vel3 = ds["hires_vel95nc"].values
    # lat3 = np.where(z3>0, lat3, np.nan)
    # lon3 = np.where(z3>0, lon3, np.nan)
    # dbz3 = np.where(z3>0, dbz3, np.nan)
    # vel3 = np.where(z3>0, vel3, np.nan)
    # z3   = np.where(z3>0, z3, np.nan)
    ds.close()
    lat_f = lat3.ravel()
    lon_f = lon3.ravel()
    z_f   = z3.ravel()
    dbz_f = dbz3.ravel()
    vel_f = vel3.ravel()

    # QC
    valid = (
        np.isfinite(lat_f) &
        np.isfinite(lon_f) &
        np.isfinite(z_f) &
        np.isfinite(dbz_f) &
        np.isfinite(vel_f) &
        (dbz_f >= DBZ_MIN)
    )

    lat_f = lat_f[valid]
    lon_f = lon_f[valid]
    z_f   = z_f[valid]
    dbz_f = dbz_f[valid]
    vel_f = vel_f[valid]


    # ==================================================
    # 3. SPATIAL MATCH
    # ==================================================

    rad_pts = np.column_stack([lat_f, lon_f])
    dist_rad, idx = tree.query(np.deg2rad(rad_pts), k=1)

    idx = idx[:,0]
    dist_m = dist_rad[:,0] * R_EARTH

    keep = dist_m <= MAX_MATCH_KM * 1000.0

    idx   = idx[keep]
    z_f   = z_f[keep]
    dbz_f = dbz_f[keep]
    vel_f = vel_f[keep]

    scantime = ds["hires_scantime"].values  # (Nt,)
    t_f = np.repeat(scantime[:, None], dbz3.shape[1], axis=1).ravel()
    t_f = t_f[valid]        # μετά το QC
    t_f = t_f[keep]         # μετά το spatial threshold
    alt3 = ds["hires_alt_nav"].values
    alt_f = np.repeat(alt3[:, None], dbz3.shape[1], axis=1).ravel()
    alt_f = alt_f[valid]
    alt_f = alt_f[keep]
    # ==================================================
    # MEAN TIME PER COLUMN (horizontal only)
    # ==================================================

    unique_cols = np.unique(idx)

    t_mean_col = np.full(nxy, np.nan)
    alt_mean_col = np.full(nxy, np.nan)
    for u in unique_cols:
        mask_col = idx == u
        t_mean_col[u] = np.mean(t_f[mask_col])
        alt_mean_col[u] = np.mean(alt_f[mask_col])

    j = idx // nx
    i = idx % nx

    # ==================================================
    # 4. VERTICAL MATCH (VECTOR)
    # ==================================================

    profiles = z_wrf[:, j, i]  # (nz, N_pixels)
    level_index = np.argmin(np.abs(profiles - z_f), axis=0)

    # ==================================================
    # 5. PREPARE AGGREGATION
    # ==================================================

    Z_f = 10.0 ** (dbz_f / 10.0)
    combined = level_index.astype(np.int64) * nxy + idx.astype(np.int64)

    # Sort by bin index
    order = np.argsort(combined)
    combined_sorted = combined[order]
    Z_sorted = Z_f[order]
    vel_sorted = vel_f[order]

    unique_bins, start_idx = np.unique(combined_sorted, return_index=True)
    end_idx = np.append(start_idx[1:], len(combined_sorted))

    # ==================================================
    # 6. ALLOCATION
    # ==================================================

    Z_sum   = np.zeros(total_possible_bins)
    ZV_sum  = np.zeros(total_possible_bins)
    N_count = np.zeros(total_possible_bins)

    P10 = np.full(total_possible_bins, np.nan)
    P50 = np.full(total_possible_bins, np.nan)
    P90 = np.full(total_possible_bins, np.nan)

    # ==================================================
    # 7. LOOP OVER POPULATED BINS ONLY
    # ==================================================

    for u, s, e in zip(unique_bins, start_idx, end_idx):

        Z_bin = Z_sorted[s:e]
        V_bin = vel_sorted[s:e]

        N = len(Z_bin)
        N_count[u] = N

        if N >= MIN_SAMPLES:

            Z_sum[u] = np.sum(Z_bin)
            ZV_sum[u] = np.sum(Z_bin * V_bin)

            P10[u] = np.percentile(Z_bin, 10)
            P50[u] = np.percentile(Z_bin, 50)
            P90[u] = np.percentile(Z_bin, 90)

    # ==================================================
    # 8. RESHAPE TO 3D
    # ==================================================

    Z_sum   = Z_sum.reshape(nz, ny, nx)
    ZV_sum  = ZV_sum.reshape(nz, ny, nx)
    N_count = N_count.reshape(nz, ny, nx)
    alt_mean = alt_mean_col.reshape(ny, nx)
    t_mean = t_mean_col.reshape(ny, nx)


    P10 = P10.reshape(nz, ny, nx)
    P50 = P50.reshape(nz, ny, nx)
    P90 = P90.reshape(nz, ny, nx)

    # ==================================================
    # 9. COMPUTE MEANS
    # ==================================================

    mask = N_count >= MIN_SAMPLES

    Z_mean = np.full_like(Z_sum, np.nan)
    dbz_3d = np.full_like(Z_sum, np.nan)
    vel_3d = np.full_like(Z_sum, np.nan)

    Z_mean[mask] = Z_sum[mask] / N_count[mask]
    dbz_3d[mask] = 10*np.log10(Z_mean[mask])
    vel_3d[mask] = ZV_sum[mask] / Z_sum[mask]




    P10_dbz = np.where(np.isfinite(P10), 10*np.log10(P10), np.nan)
    P50_dbz = np.where(np.isfinite(P50), 10*np.log10(P50), np.nan)
    P90_dbz = np.where(np.isfinite(P90), 10*np.log10(P90), np.nan)
    # ==================================================
    #Convert in 2D shapes
    # ==================================================
    horizontal_has_obs = np.any(mask, axis=0)
    j_valid, i_valid = np.where(horizontal_has_obs)
    lat_valid = lat_wrf[j_valid, i_valid]
    lon_valid = lon_wrf[j_valid, i_valid]
    dbz_valid = dbz_3d[:, j_valid, i_valid]
    z_valid = z_wrf[:, j_valid, i_valid]
    t_mean_valid = t_mean[j_valid,i_valid]
    alt_mean_valid = alt_mean[j_valid, i_valid]
    P10_dbz_valid = P10_dbz[:, j_valid, i_valid]
    P50_dbz_valid = P50_dbz[:, j_valid, i_valid]
    P90_dbz_valid = P90_dbz[:, j_valid, i_valid]
 
    

    # ==================================================
    # 10. COVERAGE DIAGNOSTICS
    # ==================================================

    num_populated_bins = len(unique_bins)
    coverage_fraction = num_populated_bins / total_possible_bins

    print("Populated bins:", num_populated_bins)
    print("Total possible bins:", total_possible_bins)
    print("Coverage fraction:", coverage_fraction)

    # ==================================================
    # 11. SAVE OUTPUT
    ds_out = xr.Dataset(
    {
        "dbz_mean": (("level","south_north","west_east"), dbz_3d),
        "doppler_mean": (("level","south_north","west_east"), vel_3d),
        "dbz_p10": (("level","south_north","west_east"), P10_dbz),
        "dbz_p50": (("level","south_north","west_east"), P50_dbz),
        "dbz_p90": (("level","south_north","west_east"), P90_dbz),
        "alt": (("south_north","west_east"), alt_mean),
        "time": (("south_north","west_east"),
                 t_mean),
        "N_samples": (("level","south_north","west_east"), N_count),
    },
    coords={
        "level": np.arange(nz),
        "XLAT": (("south_north","west_east"), lat_wrf),
        "XLONG": (("south_north","west_east"), lon_wrf),
    },
    attrs={
        "coverage_fraction": coverage_fraction,
        "num_populated_bins": num_populated_bins,
        "total_bins": total_possible_bins,
        "note": "Vectorized 3D radar→WRF collocation with percentiles",
    }
)
    ds_out["dbz_mean"].attrs["units"] = "dBZ"
    ds_out["doppler_mean"].attrs["units"] = "m s-1"
    ds_out["dbz_p10"].attrs["units"] = "dBZ"
    ds_out["dbz_p50"].attrs["units"] = "dBZ"
    ds_out["dbz_p90"].attrs["units"] = "dBZ"
    ds_out["alt"].attrs["units"] = "m"
    ds_out["time"].attrs["standard_name"] = "time"
    ds_out["N_samples"].attrs["units"] = "count"

    ds_out.to_netcdf(OUT_FILE)

    print("Full 3D super-observation saved.")
#In[]
#Plotting
import matplotlib.pyplot as plt
plt.figure(figsize=(14,6))

plt.pcolormesh(
    t_mean_valid.astype("datetime64[s]"),
    z_valid / 1000.0,
    dbz_valid,
    shading="auto",
    cmap="turbo",
    vmin=-30,
    vmax=20
)

plt.colorbar(label="Reflectivity (dBZ)")
plt.xlabel("WRF column index")
plt.ylabel("Height (km)")
plt.ylim(0,12)
plt.title("Super-Observation Curtain")
plt.tight_layout()
plt.show()
#In[]
plt.figure(figsize=(14,6))

plt.pcolormesh(
    t_mean_valid.astype("datetime64[s]"),
    z_valid / 1000.0,
    P90_dbz_valid,
    shading="auto",
    cmap="turbo",
    vmin=-30,
    vmax=20
)

plt.colorbar(label="Reflectivity (dBZ)")
plt.xlabel("WRF column index")
plt.ylabel("Height (km)")
plt.ylim(0,12)
plt.title("Super-Observation Curtain")
plt.tight_layout()
plt.show()
#In[]
plt.figure(figsize=(14,6))
plt.pcolormesh(np.repeat(scantime[:, None].astype("datetime64[s]"), dbz3.shape[1], axis=1), z3/1000.0, dbz3, shading="auto", cmap="turbo", vmin=-30, vmax=20)
plt.colorbar(label="Reflectivity (dBZ)")
plt.xlabel("Latitude")
plt.ylabel("Height (km)")
plt.ylim(0,12)
plt.title("Raw Radar Curtain")
plt.tight_layout()
plt.show()

#In[]


