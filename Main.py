import os
import pandas as pd
import json
import hashlib
from config_loader import load_config
import treatment_gc
from datetime import datetime
import numpy as np

base_dir= "gc_data"
excel_path = f"{base_dir}/settings.xlsx"
df_pipe = pd.read_excel(excel_path, sheet_name='template')
cfg = load_config()

cal_path = f"{base_dir}/calibration.xlsx"
df_cal = pd.read_excel(cal_path)

out_dir = cfg["out"]["output_dir"]
os.makedirs(out_dir, exist_ok=True)

summary = []
cache = {}


def find_ri(peaks_df, cal):
    ri_list = []
    cal = cal.sort_values("RT").reset_index(drop=True)  # Сортировка
    time_set = peaks_df['Time_min']

    for i_time in time_set:
        rt = cal["RT"].to_numpy()
        n = cal["n"].to_numpy()

        if i_time < rt[0]:
            ri_list.append("Значение ниже калибровочного порога")

        if i_time > rt[-1]:
            ri_list.append("Значение превышает калибровочный порог")

        # Ищем позицию для user_time
        pos = np.searchsorted(rt, i_time, side="left")

        if pos < len(rt) and rt[pos] == i_time:
            ri = 100 * n[pos]
            ri_list.append(round(ri, 1))

        n_min = n[pos - 1]
        t_min = rt[pos - 1]
        n_max = n[pos]
        t_max = rt[pos]
        ri = 100 * n_min + 100 * ((i_time - t_min) / (t_max - t_min))
        ri_list.append(round(ri, 1))

    peaks_df['RI'] = ri_list
    return peaks_df

def run_manager(cache, sample_file, blank_file, invert, config, config_sig):
    key = f"{sample_file}|{blank_file}|{invert}|{config_sig}"
    if key not in cache:
        cache[key] = treatment_gc.run_one(sample_file=sample_file, blank_file=blank_file, cfg=config, invert=invert)
    return cache[key]


for idx, row in df_pipe.iterrows():
    file_1 = str(row["File_1"]).strip()
    file_2 = str(row["File_2"]).strip()
    blank_1 = str(row["Blank_1"]).strip()

    blank_2 = ""
    if "Blank_2" in df_pipe.columns and pd.notna(row["Blank_2"]):
        blank_2 = str(row["Blank_2"]).strip()
    else:
        blank_2 = blank_1

    if not file_1 or not blank_1:
        continue
    cfg_sig = hashlib.md5(json.dumps(cfg["processing"], sort_keys=True).encode()).hexdigest()
    out = cfg["out"]
    proc = cfg["processing"]
    calibration = proc["peaks"]["calibration"]

    try:
        res1 = run_manager(cache, file_1, blank_1, False, cfg, cfg_sig)
        invert = out["invert"]
        res2 = run_manager(cache, file_2, blank_2, invert,  cfg, cfg_sig)
        exclude = {"final_df", "peaks_idx", "peaks"}
        res1_summary = {k: v for k, v in res1.items() if k not in exclude}
        res2_summary = {k: v for k, v in res2.items() if k not in exclude}

        df1 = res1["final_df"][["Time_min", "Intensity"]].copy()
        df2 = res2["final_df"][["Time_min", "Intensity"]].copy()
        peak_idx1 = res1["peaks_idx"]
        peak_idx2 = res2["peaks_idx"]
        peaks1 = res1["peaks"]
        peaks2 = res2["peaks"]

        if calibration:
            peaks1_ri = find_ri(peaks1, df_cal)
            peaks2_ri = find_ri(peaks2, df_cal)
        # сравнение образцов по Time_min
        compare_df = pd.merge(df1, df2, on="Time_min", how="outer").sort_values("Time_min")
        treatment_gc.show_compare_spectra(df1, df2, peak_idx1, peak_idx2, color1='blue', color2='red',
                                          label1=file_1, label2=file_2, subspt=True)

        os.makedirs(cfg["out"]["output_dir"], exist_ok=True)
        now = datetime.now()
        date_name = now.strftime("%d-%m-%Y")
        summary_path = os.path.join(cfg["out"]["output_dir"], f"summary_{date_name}.xlsx")
        out_path1 = os.path.join(cfg["out"]["output_dir"], f"{file_1}.xlsx")
        out_path2 = os.path.join(cfg["out"]["output_dir"], f"{file_2}.xlsx")
        pd.DataFrame(summary).to_excel(summary_path, index=False)
        with pd.ExcelWriter(out_path1, engine='openpyxl') as writer:
            df1.to_excel(writer, sheet_name="Chromatogram", index=False)
            peaks1.to_excel(writer, sheet_name="Peaks", index=False)
        with pd.ExcelWriter(out_path2, engine='openpyxl') as sec_writer:
            df2.to_excel(sec_writer, sheet_name="Chromatogram", index=False)
            peaks2.to_excel(sec_writer, sheet_name="Peaks", index=False)

        summary.append({"sample_file": file_1, "status": "ok", **res1_summary})
        summary.append({"sample_file": file_2, "status": "ok", **res2_summary})
        print("Pipeline successfully completed!")
    except Exception as e:
        summary.append({"sample_file": file_1, "status": "error", "error": str(e)})
        summary.append({"sample_file": file_2,   "status": "error", "error": str(e)})
        print(f"Pipeline completed with error {e}")





