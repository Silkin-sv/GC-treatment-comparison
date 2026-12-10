from copy import deepcopy
import pandas as pd


BASE = {
    "data": {
        "base_dir": "gc_data",
        "sec_dir": None,
        "sample_glob": "*.csv",
        "exclude_files": [],
        "skip_rows": 2,
    },
    "out": {
        "output_dir": "results",
        "save_plots": True,
        "show_plots": False,
        "plot_peak_labels": True,
        "invert": True
    },
    "processing": {
        "base_correction": {"half_window": 60, "show_baseline": False},
        "snr": {"use_max_noise": True, "height_percent": 0.05},
        "tolerance": {"inx_tolerance": 1, "half_window": 60, "show_baseline": False},
        "trim": {"tail_cut_mode": "auto", "pct": 99.5, "min_run": 3, "side": "right", "cut_time_left": 1.5,
                 "cut_time_right": 30.0},
        "peaks": {"peaks_mult": 2.0, "calibration": False}
    },
}

# USER_CONFIG = {
#     "data": {"sec_dir": "Soil"},
#     "processing": {"peaks": {"k": 15.0, "peaks_mult": 15.0}, "trim":{"tail_cut_mode": "manual", "side": "both",
#                                                                    "cut_time_left": 3.0, "cut_time_right": 20.0}}
# }

# USER_CONFIG = {
#     "data": {"sec_dir": "ASC"},
#     "processing": {"peaks": {"k": 2.0, "peaks_mult": 2.0}, "trim":{"tail_cut_mode": "manual", "side": "both",
#                                                                    "cut_time_left": 5.5, "cut_time_right": 20.0}}
# }


def dict_diff(base, new):
    result = {}
    for key, value in new.items():
        if key not in base:
            result[key] = value
            continue

        base_value = base[key]

        if isinstance(value, dict) and isinstance(base_value, dict):
            sub_diff = dict_diff(base_value, value)
            if sub_diff:
                result[key] = sub_diff
        else:
            if value != base_value:
                result[key] = value

    return result

def load_user_config_from_excel(excel_path, base_config):
    sheets = pd.read_excel(excel_path, sheet_name=None)

    full_config_from_excel = {}

    for section in ("data", "out", "processing"):
        if section not in sheets:
            continue

        df = sheets[section].copy()
        df.columns = [str(c).strip().lower() for c in df.columns]
        df.drop('description', axis=1, inplace=True)
        df["name"] = df["name"].ffill()
        subname = "subname" in df.columns

        section_dict = {}

        for _, row in df.iterrows():
            user = row["user_value"]

            if pd.isna(user):
                continue

            name = str(row["name"]).strip()

            if not subname:
                section_dict[name] = user
            else:
                subn = row["subname"]

                if pd.isna(subn):
                    section_dict[name] = user
                else:
                    subn = str(subn).strip()

                    if name not in section_dict:
                        section_dict[name] = {}
                section_dict[name][subn] = user

        if section_dict:
            full_config_from_excel[section] = section_dict

    user_config = {}
    for section, section_values in full_config_from_excel.items():
        base_section = base_config.get(section, {})
        diff = dict_diff(base_section, section_values)
        if diff:
            user_config[section] = diff

    return user_config
def _deep_update(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst

def load_config():
    cfg = deepcopy(BASE)
    _deep_update(cfg, USER_CONFIG)
    return cfg

excel_path = "gc_data/settings.xlsx"
USER_CONFIG = load_user_config_from_excel(excel_path, BASE)