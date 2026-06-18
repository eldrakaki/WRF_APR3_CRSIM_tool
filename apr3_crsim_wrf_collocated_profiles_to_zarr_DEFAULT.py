#In[]
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This script collocates APR-3 airborne radar observations with CRSIM-simulated and WRF model fields
along the aircraft track. For each time snapshot, vertically collocated profiles are extracted,
interpolated, and written incrementally to a single Zarr dataset using a memory-efficient approach.
"""
import os
import sys
import gc
from glob import glob

import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset
from wrf import getvar
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt

# ======================================================
# USER SETTINGS
# ======================================================
EXCEL_FILE = "D:\\ASKOS\\codes\\RADAR_OBS\\aircraft_WRF_collocation_ALL_snapshots_090922.xlsx"
EXPERIMENT_NAME = "DEFAULT"
APR3_DIR  = "D:\\ASKOS\\data\\RADAR\\cpexcv-APR3_DC8_20220909_R0_figs\\cpexcv-APR3_DC8_20220909_R0"
CRSIM_DIR = f"D:\\ASKOS\\data\\MODEL\\{EXPERIMENT_NAME}_crsim_90"
WRF_DIR   = f"D:\\ASKOS\\data\\MODEL\\{EXPERIMENT_NAME}"

output_dir = f"D:\\ASKOS\\codes\\RADAR_OBS\\{EXPERIMENT_NAME}_APR3_Wband_WRF_collocation_plots"
os.makedirs(output_dir, exist_ok=True)
#get apr3 name from excel from APR3_DIR and use it to name the zarr file
profile_name='cpexcv-APR3_DC8_20220909_R0_20220909_183000_hires'
ZARR_PATH = os.path.join(output_dir, f"{profile_name}_{EXPERIMENT_NAME}profiles.zarr")


# ======================================================
# READ EXCEL
# ======================================================
df = pd.read_excel(EXCEL_FILE)
df["time_hires"] = pd.to_datetime(df["time_hires"])

# df = df[
#     (df["time_hires"].dt.time >= pd.to_datetime("18:30").time()) &
#     (df["time_hires"].dt.time <= pd.to_datetime("18:36").time())
# ]
df = df[
    (df["time_hires"].dt.time > pd.to_datetime("18:33:07").time()) &
    (df["time_hires"].dt.time <= pd.to_datetime("18:36").time())
]
# ======================================================
# MAIN LOOP
# ======================================================
profile_idx = 2529
first_write = True

for idx, r in df.iterrows():

    print(f"[INFO] Processing {idx+1}/{len(df)}")

    apr3_path = os.path.join(APR3_DIR, r["apr3_file"])
    wrf_path  = os.path.join(WRF_DIR,  r["wrfout_file"])

    crsim_stub = (
        r["wrfout_file"].replace("wrfout_", "crsimout_")
        + f"_i{int(r['i'])}_j{int(r['j'])}_k{int(r['k'])}_h"
    )

    matches = glob(os.path.join(CRSIM_DIR, f"{crsim_stub}*"))
    if not matches:
        print("[WARN] CRSIM file not found")
        continue

    crsim_path = matches[0]

    if not (os.path.exists(apr3_path) and os.path.exists(wrf_path)):
        print("[WARN] Missing input file")
        continue

    # --------------------------------------------------
    # READ APR3
    # --------------------------------------------------
    ds_apr = xr.open_dataset(apr3_path)

    times_apr = ds_apr["hires_scantime"].values.astype("datetime64[s]")
    it = np.abs(times_apr - np.datetime64(r["time_hires"])).argmin()

    if times_apr[it] != np.datetime64(r["time_hires"]):
        print("[ERROR] Time mismatch")
        sys.exit(1)

    bins_alt   = ds_apr["hires_alt3D"].isel(N_time_hi=it).values
    z_apr     = ds_apr["hires_z95n"].isel(N_time_hi=it).values
    vel_apr   = ds_apr["hires_vel95nc"].isel(N_time_hi=it).values
    height_apr = ds_apr["hires_alt_nav"][it].values

    mask_apr = (bins_alt >= 0) & (bins_alt <= height_apr)

    bins_alt_masked = np.where(mask_apr, bins_alt, np.nan)
    z_apr_masked    = np.where(mask_apr, z_apr, np.nan)
    vel_apr_masked  = np.where(mask_apr, vel_apr, np.nan)

    ds_apr.close()

    # --------------------------------------------------
    # READ CRSIM
    # --------------------------------------------------
    ds_crsim = xr.open_dataset(crsim_path)

    xx, yy = np.where(
        (ds_crsim["xlat"].values == r["model_lat"]) &
        (ds_crsim["xlong"].values == r["model_lon"])
    )

    height_col = ds_crsim["height"].values[:, xx[0], yy[0]]
    #zhh_col    = ds_crsim["Zhh"].values[:, xx[0], yy[0]]
    # zvv_col    = ds_crsim["Zvv"].values[:, xx[0], yy[0]]
    # zvh_col    = ds_crsim["Zvh"].values[:, xx[0], yy[0]]
    # dv_col     = ds_crsim["DV"].values[:, xx[0], yy[0]]
    # dv90_col   = ds_crsim["DV90"].values[:, xx[0], yy[0]]
    
    
    zhh_col = np.median(ds_crsim["Zhh"].values[:, xx[0]-1:xx[0]+2, yy[0]-1:yy[0]+2], axis=(1,2))
    zvv_col = np.median(ds_crsim["Zvv"].values[:, xx[0]-1:xx[0]+2, yy[0]-1:yy[0]+2], axis=(1,2))
    zvh_col = np.median(ds_crsim["Zvh"].values[:, xx[0]-1:xx[0]+2, yy[0]-1:yy[0]+2], axis=(1,2))
    dv_col  = np.median(ds_crsim["DV"].values[:, xx[0]-1:xx[0]+2, yy[0]-1:yy[0]+2], axis=(1,2))
    dv90_col= np.median(ds_crsim["DV90"].values[:, xx[0]-1:xx[0]+2, yy[0]-1:yy[0]+2], axis=(1,2))

    mask_crsim = (height_col >= 0) & (height_col <= height_apr)

    height_col_masked = np.where(mask_crsim, height_col, np.nan)
    zhh_col_masked    = np.where(mask_crsim, zhh_col, np.nan)
    zvv_col_masked    = np.where(mask_crsim, zvv_col, np.nan)
    zvh_col_masked    = np.where(mask_crsim, zvh_col, np.nan)
    dv_col_masked     = np.where(mask_crsim, dv_col, np.nan)
    dv90_col_masked   = np.where(mask_crsim, dv90_col, np.nan)

    ds_crsim.close()

    # --------------------------------------------------
    # READ WRF
    # --------------------------------------------------
    ds_wrf = xr.open_dataset(wrf_path)

    wrf_nc = Dataset(wrf_path)
    height_wrf = getvar(wrf_nc, "height", timeidx=0).values
    wrf_nc.close()

    height_wrf_col = height_wrf[:, r["i"], r["j"]]
    # qcloud = ds_wrf["QCLOUD"].isel(Time=0).values[:, r["i"], r["j"]]
    # qice   = ds_wrf["QICE"].isel(Time=0).values[:, r["i"], r["j"]]
    # qgraup = ds_wrf["QGRAUP"].isel(Time=0).values[:, r["i"], r["j"]]
    # qsnow  = ds_wrf["QSNOW"].isel(Time=0).values[:, r["i"], r["j"]]
    # qrain  = ds_wrf["QRAIN"].isel(Time=0).values[:, r["i"], r["j"]]

    #take the median of the 3x3 grid around the point to reduce noise
    qcloud = np.median(ds_wrf["QCLOUD"].isel(Time=0).values[:, r["i"]-1:r["i"]+1, r["j"]-1:r["j"]+1], axis=(1,2))
    qice   = np.median(ds_wrf["QICE"].isel(Time=0).values[:, r["i"]-1:r["i"]+1, r["j"]-1:r["j"]+1], axis=(1,2))
    qgraup = np.median(ds_wrf["QGRAUP"].isel(Time=0).values[:, r["i"]-1:r["i"]+1, r["j"]-1:r["j"]+1], axis=(1,2))
    qsnow  = np.median(ds_wrf["QSNOW"].isel(Time=0).values[:, r["i"]-1:r["i"]+1, r["j"]-1:r["j"]+1], axis=(1,2))
    qrain  = np.median(ds_wrf["QRAIN"].isel(Time=0).values[:, r["i"]-1:r["i"]+1, r["j"]-1:r["j"]+1], axis=(1,2))    

    mask_wrf = (height_wrf_col >= 0) & (height_wrf_col <= height_apr)

    height_wrf_col_masked = np.where(mask_wrf, height_wrf_col, np.nan)
    qcloud_masked = np.where(mask_wrf, qcloud, np.nan)
    qice_masked   = np.where(mask_wrf, qice, np.nan)
    qgraup_masked = np.where(mask_wrf, qgraup, np.nan)
    qsnow_masked  = np.where(mask_wrf, qsnow, np.nan)
    qrain_masked  = np.where(mask_wrf, qrain, np.nan)

    ds_wrf.close()

    # --------------------------------------------------
    # INTERPOLATE APR3 → CRSIM HEIGHTS
    # --------------------------------------------------
    fz  = interp1d(bins_alt_masked, z_apr_masked, bounds_error=False)
    fv  = interp1d(bins_alt_masked, vel_apr_masked, bounds_error=False)

    z_apr_interp   = fz(height_col_masked)
    vel_apr_interp = fv(height_col_masked)

    # --------------------------------------------------
    # BUILD DATASET (1 PROFILE)
    # --------------------------------------------------
    ds_profile = xr.Dataset(
        data_vars=dict(
            bins_alt=(("N_profile", "N_levels"), bins_alt_masked[None, :]),
            z_apr=(("N_profile", "N_levels"), z_apr_masked[None, :]),
            vel_apr=(("N_profile", "N_levels"), vel_apr_masked[None, :]),

            height_crsim=(("N_profile", "N_model_levels"), height_col_masked[None, :]),
            zhh_col=(("N_profile", "N_model_levels"), zhh_col_masked[None, :]),
            zvv_col=(("N_profile", "N_model_levels"), zvv_col_masked[None, :]),
            zvh_col=(("N_profile", "N_model_levels"), zvh_col_masked[None, :]),
            dv_col=(("N_profile", "N_model_levels"), dv_col_masked[None, :]),
            dv90_col=(("N_profile", "N_model_levels"), dv90_col_masked[None, :]),

            height_wrf=(("N_profile", "N_model_levels"), height_wrf_col_masked[None, :]),
            qcloud=(("N_profile", "N_model_levels"), qcloud_masked[None, :]),
            qice=(("N_profile", "N_model_levels"), qice_masked[None, :]),
            qgraupel=(("N_profile", "N_model_levels"), qgraup_masked[None, :]),
            qsnow=(("N_profile", "N_model_levels"), qsnow_masked[None, :]),
            qrain=(("N_profile", "N_model_levels"), qrain_masked[None, :]),

            z_apr_interp=(("N_profile", "N_model_levels"), z_apr_interp[None, :]),
            vel_apr_interp=(("N_profile", "N_model_levels"), vel_apr_interp[None, :]),
        ),
        coords=dict(
            N_profile=[profile_idx],
            lat=("N_profile", [r["lat_hires"]]),
            lon=("N_profile", [r["lon_hires"]]),
            time=("N_profile", [np.datetime64(r["time_hires"])]),
            height_aircraft=("N_profile", [height_apr]),
        )
    )

    # --------------------------------------------------
    # PLOTTING (diagnostic, per profile)
    # --------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12, 6))

    # Reflectivity
    ax[0].plot(z_apr_masked, bins_alt_masked, label="APR3 Z95n", color="blue")
    ax[0].plot(z_apr_interp, height_col_masked, "--", label="APR3 interp", color="cyan")
    ax[0].plot(zhh_col_masked, height_col_masked, label="CRSIM Zhh", color="red")
    ax[0].plot(zvv_col_masked, height_col_masked, label="CRSIM Zvv", color="green")
    ax[0].plot(zvh_col_masked, height_col_masked, label="CRSIM Zvh", color="orange")
    ax[0].set_xlabel("Reflectivity (dBZ)")
    ax[0].set_ylabel("Height (m)")
    ax[0].set_title("Reflectivity")
    
    # Doppler velocity
    ax[1].plot(vel_apr_masked, bins_alt_masked, label="APR3 Vel", color="blue")
    ax[1].plot(vel_apr_interp, height_col_masked, "--", label="APR3 interp", color="cyan")
    ax[1].plot(dv_col_masked, height_col_masked, label="CRSIM DV", color="red")
    ax[1].plot(dv90_col_masked, height_col_masked, label="CRSIM DV90", color="green")
    ax[1].set_xlabel("Velocity (m s$^{-1}$)")
    ax[1].set_ylabel("Height (m)")
    ax[1].set_title("Doppler velocity")
    
    # Hydrometeors
    hydro_sum = (
        qcloud_masked + qice_masked +
        qgraup_masked + qsnow_masked + qrain_masked
    )

    ax[2].plot(hydro_sum, height_wrf_col_masked, color="green")
    ax[2].set_xlabel("log10 of Hydrometeor mixing ratio (kg kg$^{-1}$)")
    ax[2].set_ylabel("Height (m)")
    ax[2].set_title("WRF hydrometeors")
    ax[0].set_xlim(-50, 50)
    ax[1].set_xlim(-10, 10) 
    ax[2].set_xlim(-15, 15)
    
    # Axis limits (consistent across profiles)
    for a in ax:
        a.set_ylim(0, height_apr + 1000)
        a.legend(loc="best")
        a.grid()
        

    # Save and immediately close
    time_str = r["time_hires"].strftime("%Y%m%d_%H%M%S")
    fig.suptitle(f"Profile {profile_idx} – {time_str}")
    fig.savefig(os.path.join(output_dir, f"profile_{profile_idx:05d}.png"))

    plt.close(fig)
    del fig, ax


    # --------------------------------------------------
    # WRITE (APPEND)
    # --------------------------------------------------
    if first_write:
        ds_profile.to_zarr(
            ZARR_PATH,
            mode="w"
        )
        first_write = False
    else:
        ds_profile.to_zarr(
            ZARR_PATH,
            mode="a",
            append_dim="N_profile"
        )

    profile_idx += 1

    ds_profile.close()
    #Make the plot 

    del ds_profile, ds_apr, ds_crsim, ds_wrf, z_apr_interp, vel_apr_interp, bins_alt_masked, z_apr_masked, vel_apr_masked,
    del height_col_masked, zhh_col_masked, zvv_col_masked, zvh_col_masked, dv_col_masked, dv90_col_masked,
    del height_wrf_col_masked, qcloud_masked, qice_masked, qgraup_masked, qsnow_masked, qrain_masked
    del height_col, zhh_col, zvv_col, zvh_col, dv_col, dv90_col, height_wrf_col, qcloud, qice, qgraup, qsnow, qrain
    del bins_alt, z_apr, vel_apr
    
    gc.collect()

print(f"✔ DONE — profiles written to {ZARR_PATH}")
#In[]