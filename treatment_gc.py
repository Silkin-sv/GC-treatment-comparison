import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from scipy.signal import find_peaks, peak_widths
from scipy.ndimage import grey_opening
from config_loader import load_config
from collections import namedtuple

def all_params():
    cfg = load_config()
    return cfg


def dataloader(base_dir, sec_dir, file, skiprows):
    if sec_dir is not None:
        data_path = f"{base_dir}/{sec_dir}/{file}.csv"
    else:
        data_path = f"{base_dir}/{file}.csv"

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{file} не найден: {data_path}")
    # Извлекаем название
    with open(data_path, 'r') as f:
        first_line = f.readline().strip()
        path_in_file = first_line.split(' ')[0]
        name = os.path.basename(path_in_file).replace('.D', '')

    # Извлекаем данные
    gc_df = pd.read_csv(data_path, skiprows=skiprows, header=None, names=['Time_min', 'Intensity'])
    return gc_df, name


def base_correction(df, half_window, show_baseline):
    """
    Построение базовой линии и последующее спрямление "горбатой" хроматограммы. Параметр half_window=60
     считается оптимальным. Значение 30 дает базовую линию, залезающуюю на пики, а 120 лежит ниже линии шума.
      show_baseline - визуальный просмотр базовой линии и выпрямленной хроматограммы. По умолчанию показ выключен.
    """

    size = 2 * half_window + 1
    # data
    x = df['Time_min'].values
    y = df['Intensity'].values

    baseline_morph = grey_opening(y, size=size)
    baseline_series = pd.Series(baseline_morph)
    corrected_morph = y - baseline_morph
    corrected_df = pd.Series(corrected_morph, name='Intensity')
    # Визуализация
    if show_baseline:
        plt.figure(figsize=(10, 4))
        plt.plot(x, y, label='Original', color='C0', linewidth=0.8)
        plt.plot(x, baseline_morph, label='Baseline (morph opening)', color='C3', linewidth=1.2)
        plt.plot(x, corrected_morph, label='Corrected', color='C1', linewidth=0.9)
        plt.legend()
        plt.xlabel('Time_min')
        plt.ylabel('Intensity')
        plt.tight_layout()
        plt.show()

    return Baselines(corrected_df, baseline_series)


def signaltonoise(df, use_max_noise, height_percent):
    """
       Вычисляет соотношение сигнал шум. Исходя из этого значения определяется хроматографический пик.
        Однако изначально мы не знаем что есть пик, поэтому делаем предположение, что пик это интенсивности, лежащие выше
         величины height_percent. height_percent - это доля от максимальной интенсивности на хроматограмме.
          height_percent=0.05 означает предположение, что пиком является интенсивность выше 5% от максимума. Чем больше
          height_percent, тем меньше предполагаемых пиков набирается в статистику.
          При низком height_percent в статистику попадают шумы
       """

    time = df['Time_min'].values
    intens = df['Intensity'].values

    # Находим ширину на полувысоте
    min_height = max(intens) * height_percent
    peaks, props = find_peaks(intens, height=min_height)
    widths_pts, h_eval, left_ips, right_ips = peak_widths(intens, peaks, rel_height=0.5)
    # Переводим ширину из "точек" в ось x
    idx = np.arange(len(time))
    left_x = np.interp(left_ips, idx, time)
    right_x = np.interp(right_ips, idx, time)
    fwhm = right_x - left_x
    fwhm_param = {
        "n_peaks": len(fwhm),
        "fwhm_mean": np.mean(fwhm),
        "fwhm_median": np.median(fwhm),
        "fwhm_min": np.min(fwhm),
        "fwhm_max": np.max(fwhm)}

    win_size = 2 * np.mean(fwhm)

    signal = np.max(intens)

    time_arr = np.array(time)
    intens_arr = np.array(intens)

    snr_arr = []
    for left_mz in np.arange(np.min(time), np.max(time) - win_size, step=win_size):
        right_mz = left_mz + win_size

        noise_indices = np.where((time_arr >= left_mz) & (time_arr <= right_mz))[0]
        noise_value = intens_arr[noise_indices]
    # Среднеквадратичное отклонение шума как мера "шумов"
        if noise_value.size > 0:
            noise_std = np.std(noise_value)
            if noise_std > 0:
                snr = signal / noise_std
                snr_arr.append(snr)
    if use_max_noise:
        snr_value = np.max(snr_arr)
    else:
        # Усреднение областей шума
        snr_arr.sort(reverse=True)
        noise_arr = []
        for i in snr_arr:
            if np.max(snr_arr) / i < 3:
                noise_arr.append(i)
        snr_value = sum(noise_arr) / len(noise_arr)

    return snr_value

def estimate_tolerance(df_s, df_blank, inx_tolerance, half_window, height_percent, use_max_noise):
    """
    Находим порог отклонения времен удерживания. В диапазоне этого временного порога при наложении одной хроматограммы
     на другую пики считаются относящимися к одному и тому же компоненту. Здесь же находится среднее соотношение сигнал-шум
     между snr хроматограмм образца и фона.
    """

    blank_correct, _ = base_correction(df_blank, half_window=half_window, show_baseline=False)
    sample_correct, _ = base_correction(df_s, half_window=half_window, show_baseline=False)

    blank_time = pd.Series(df_blank['Time_min']).reset_index(drop=True)
    sample_time = pd.Series(df_s['Time_min']).reset_index(drop=True)
    snr_blank = signaltonoise(df_blank, use_max_noise, height_percent)
    snr_sample = signaltonoise(df_s, use_max_noise, height_percent)

    blank_peaks = peak_search(blank_correct, blank_time, snr_blank)
    sample_peaks = peak_search(sample_correct, sample_time, snr_sample)

    merged = pd.merge_asof(
        left=blank_peaks.sort_values('index'),
        right=sample_peaks.sort_values('index'),
        on='index',
        direction='nearest',
        tolerance=inx_tolerance,
        suffixes=('_blank', '_sample'))

    merged['delta_time'] = (merged['Time_min_sample'] - merged['Time_min_blank']).abs()
    dt_max = merged['delta_time'].max()
    tolerance = dt_max * 2

    return tolerance, snr_blank, snr_sample


def peak_search(int_series, time_ser, snr_value):
    list_intensities = [x for x in int_series]
    min_height = snr_value
    peaks, props = find_peaks(list_intensities, height=min_height)

    peak_df = pd.DataFrame({
        'index': pd.Series(peaks),
        'value': props["peak_heights"]})

    peak_df['Time_min'] = time_ser.iloc[peak_df['index'].astype(int)].values

    return peak_df

def data_normalization(df_s, df_blank, snr_blank, snr_sample, half_window, tolerance=None):
    """
    Выравниваем интенсивности относительно фоновой хроматограммы. Обычно интенсивности фоновой хроматограммы выше,
    чем интенсивности хроматограмм образцов. При вычитании фоновой хроматограммы из хроматограммы образца,
    в таком случае получаются отрицательные пики. Чтобы этого не происходило, нужно нормализовать интенсивности
    хроматограммы образца, т.е. дифференциально "подтянуть" интенсивности тех пиков, которые есть в хроматограмме фона.
    """
    if tolerance is None:
        tolerance = estimate_tolerance(df_s, df_blank)

    blank_correct = base_correction(df_blank, half_window=half_window, show_baseline=False)
    sample_correct = base_correction(df_s, half_window=half_window, show_baseline=False)

    blank_time = pd.Series(df_blank['Time_min']).reset_index(drop=True)
    sample_time = pd.Series(df_s['Time_min']).reset_index(drop=True)
    blank_peaks = peak_search(blank_correct.corrected_df, blank_time, snr_value=snr_blank)
    sample_peaks = peak_search(sample_correct.corrected_df, sample_time, snr_value=snr_sample)

    if blank_peaks.empty or sample_peaks.empty:
        return df_s.copy(deep=True)

    # Определяем k в пределах допуска по времени
    blank_peaks = blank_peaks[['Time_min', 'value']].copy()
    sample_peaks = sample_peaks[['Time_min', 'value']].copy()

    time_merged = pd.merge_asof(
        left=blank_peaks,
        right=sample_peaks,
        on='Time_min',
        direction='nearest',
        tolerance=tolerance,
        suffixes=('_blank', '_sample'))

    if time_merged.empty:
        return df_s.copy(deep=True)
    time_merged = time_merged.dropna(subset=["value_blank", "value_sample"]).copy()

    time_merged = time_merged[time_merged['value_sample'] > 0].copy()
    time_merged['k'] = time_merged['value_blank'] / time_merged['value_sample']

    peaks_to_normalize = time_merged[time_merged['k'] > 1][["Time_min", "value_blank"]].copy()
    peaks_to_normalize = peaks_to_normalize.rename(columns={"value_blank": "norm_intensity"})
    time_merged['norm_intensity'] = time_merged['k'] * time_merged['value_sample']

    # Вставляем отнормированные интенсивности в sample_df
    norm_df_s = pd.DataFrame({'Time_min': df_s['Time_min'],
                              'Correct_Intensity': sample_correct.corrected_df})
    matched = pd.merge_asof(left=norm_df_s,
                            right=peaks_to_normalize,
                            on='Time_min',
                            direction='nearest',
                            tolerance=tolerance)

    peak_pairs = matched.loc[matched['norm_intensity'] > 0, ['Time_min', 'Correct_Intensity', 'norm_intensity']].copy()
    peak_pairs = peak_pairs.sort_values("Time_min")

    time_diff = peak_pairs["Time_min"].diff().abs()
    groups = (time_diff > 2 * tolerance).cumsum()

    def normalize_peak_group(grp):
        result = grp.copy()
        source_peak_height = result["Correct_Intensity"].max()
        targets = result["norm_intensity"].dropna()

        if targets.empty:
            result["Normalized_Intensity"] = result["Correct_Intensity"]
            return result
        target_peak_height = targets.iloc[0]
        scale = target_peak_height / source_peak_height
        result["Normalized_Intensity"] = result["Correct_Intensity"] * scale

        return result

    normalized_groups = []
    for group_id, group in peak_pairs.groupby(groups):
        normalized_group = normalize_peak_group(group)
        normalized_group["group_id"] = group_id
        normalized_groups.append(normalized_group)

    normalized_peaks = pd.concat(normalized_groups, ignore_index=True)
    insert_df = normalized_peaks[["Time_min", "Normalized_Intensity"]].copy()
    insert_df = insert_df.sort_values("Time_min")

    mapping = insert_df.set_index("Time_min")["Normalized_Intensity"]
    matched['norm_intensity'] = matched['Time_min'].map(mapping).fillna(matched['norm_intensity'])

    mask = matched['norm_intensity'].notna()
    norm_df_s_result = norm_df_s.copy(deep=True)
    replacements = matched.loc[mask, 'norm_intensity']
    norm_df_s_result.loc[replacements.index, 'Intensity'] = replacements.values
    norm_df_s_result['Intensity'] = norm_df_s_result['Intensity'].fillna(norm_df_s_result['Correct_Intensity'])

    norm_df_blank = pd.DataFrame({'Time_min': df_blank['Time_min'].to_numpy(),
                                  'Intensity': blank_correct.corrected_df.to_numpy()})

    matched_sub = pd.merge_asof(left=norm_df_s_result,
                                right=norm_df_blank.rename(columns={'Intensity': 'Blank_Intensity'}),
                                on='Time_min', direction='nearest', tolerance=tolerance)
    matched_sub['Intensity_minus_blank'] = matched_sub["Intensity"] - matched_sub['Blank_Intensity']
    minus_blank_df = matched_sub[['Time_min', 'Intensity_minus_blank']].rename(
        columns={'Intensity_minus_blank': 'Intensity'})

    positive = peak_search(minus_blank_df['Intensity'], minus_blank_df['Time_min'], snr_sample)
    negative = peak_search(-minus_blank_df['Intensity'], minus_blank_df['Time_min'], snr_sample)

    candidates = []
    for p in positive['Time_min']:
        for n in negative['Time_min']:
            delta_time = abs(p - n)
            if delta_time <= (tolerance / 2):
                candidates.append({"positive": p, "negative": n, "delta_time": delta_time})

    if not candidates:
        return minus_blank_df

    candidates.sort(key=lambda item: item["delta_time"])
    used_positive = set()
    used_negative = set()
    artifacts = []

    for candidate in candidates:
        p = candidate["positive"]
        n = candidate["negative"]

        if p in used_positive:
            continue

        if n in used_negative:
            continue

        used_positive.add(p)
        used_negative.add(n)

        artifacts.append({
            "positive_time": p,
            "negative_time": n,
            "delta_time": candidate["delta_time"]})
    artifacts_df = pd.DataFrame(artifacts)
    remove_time = set(artifacts_df["positive_time"]).union(artifacts_df["negative_time"])
    minus_blank_df = minus_blank_df.loc[~minus_blank_df["Time_min"].isin(remove_time)]

    return minus_blank_df


def original_form(sub_df, df_s, df_blank, half_window):
    _, baseline_sample = base_correction(df_s, half_window=half_window, show_baseline=False)
    _, baseline_blank = base_correction(df_blank, half_window=half_window, show_baseline=False)

    with_baslines_df = sub_df.assign(baseline_sample=baseline_sample, baseline_blank=baseline_blank)
    with_baslines_df['substracted_baseline'] = with_baslines_df['baseline_sample'] - with_baslines_df['baseline_blank']
    with_baslines_df['original_form'] = with_baslines_df[['Intensity', 'substracted_baseline']].sum(axis=1)
    recovery_df = with_baslines_df[['Time_min', 'original_form']].rename(columns={'original_form': 'Intensity'})

    return recovery_df

def tail_cut(t, y, pct, min_run, side):
    """
    Устраняет артифакты на хроматограмме. Функция выполняет автоматическую обрезку краев хроматограммы.
    Резкость обрезки настраивается min_run - количество непрерывно идущих значений на резком скачке.
     Нельзя ставить min-run = 1, т.к. это единичный
     скачок, т.е. пик, а не артифакт. Чем больше значение min_run, тем мягче условия обрезки.
     pct - порог в процентах, ниже которого лежит 99.5% всех значений |dy|. Отсекается (100 - pct) самых резких наклонов
     Если сделать 99.9% — фильтр мягче, отрезка 0,1% экстремальных подъемов или обвалов.
     99.0–99.3% - агрессивная обрезка, есть опасность отрезать пик.
    С какой стороны обрезать указывается в side - 'right' - справа, 'left' - слева, 'both' - и слева и справа.
    """

    dy = np.gradient(y, t)
    ady = np.abs(dy)
    # Порог
    thr = np.percentile(ady, pct)
    # Плохие точки (слишком резкий наклон)
    bad = ady >= thr
    bad_i = np.flatnonzero(bad)  # индексы, где bad=True
    if bad_i.size == 0:
        original_df = pd.DataFrame({'Time_min': t, 'Intensity': y})
        return original_df

    # Разбиваем bad_i на непрерывные группы
    splits = np.where(np.diff(bad_i) > 1)[0] + 1
    groups = np.split(bad_i, splits)
    groups = [g for g in groups if g.size >= min_run]

    # Начинаем справа
    if len(groups) == 0:
        original_df = pd.DataFrame({'Time_min': t, 'Intensity': y})
        return original_df

    n = len(y)
    # Правая обрезка: берём самую правую группу
    if side == 'right':
        g = groups[-1]
        g_start, g_end = int(g[0]), int(g[-1])

        idx_end = g_start - 1
        x_correct = t[:idx_end]
        y_correct = y[:idx_end]
        correct_df = pd.DataFrame({'Time_min': x_correct, 'Intensity': y_correct})
        return correct_df

    # Левая обрезка: берём самую левую группу
    elif side == 'left':
        g = groups[0]
        cut_start = int(g[-1]) + 1  # всё левее и саму группу отбрасываем
        x_correct = t[cut_start:]
        y_correct = y[cut_start:]
        correct_df = pd.DataFrame({'Time_min': x_correct, 'Intensity': y_correct})
        return correct_df

    # Обрезка с двух краёв
    elif side == 'both':
        g_left = groups[0]
        g_right = groups[-1]
        left_idx = int(g_left[-1]) + 1
        right_idx = int(g_right[0])

        x_correct = t[left_idx:right_idx]
        y_correct = y[left_idx:right_idx]
        correct_df = pd.DataFrame({'Time_min': x_correct, 'Intensity': y_correct})
        return correct_df

    else:
        raise ValueError("side должен быть 'right', 'left' или 'both'")


def manual_cut_by_time(df, side, cut_time_left=None, cut_time_right=None):
    side = side.strip().lower()
    featured_df = df.copy()

    def nearest_position(cut_time):
        nearest_idx = (featured_df["Time_min"] - cut_time).abs().idxmin()
        pos = featured_df.index.get_loc(nearest_idx)

        return nearest_idx, pos, featured_df.loc[nearest_idx, "Time_min"]

    if side == 'right':
        idx_r, pos_r, t_r = nearest_position(cut_time_right)

        cut_df = featured_df.iloc[:pos_r]

    elif side == 'left':
        idx_l, pos_l, t_l = nearest_position(cut_time_left)

        cut_df = featured_df.iloc[pos_l + 1:]

    elif side == 'both':
        idx_l, pos_l, t_l = nearest_position(cut_time_left)
        idx_r, pos_r, t_r = nearest_position(cut_time_right)
        # Нормализуем порядок, если пользователь ввёл наоборот
        left_pos, right_pos = sorted([pos_l, pos_r])

        cut_df = featured_df.iloc[left_pos + 1:right_pos].copy()

    else:
        raise ValueError("side должен быть 'right', 'left' или 'both'")

    cut_df.reset_index(drop=True, inplace=True)
    return cut_df


def show_spectrum(work_df, pks, color, name, subsript):
    plt.figure(figsize=(12, 6))
    plt.plot(work_df['Time_min'], work_df['Intensity'], linewidth=1, color=color, alpha=0.7)
    # Настройки графика
    plt.xlabel('Time (min)', fontsize=12)
    plt.ylabel('Intensity', fontsize=12)
    plt.title(f'{name}', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if subsript:
        for peak in pks:  # Подписываем значения пиков
            plt.text(work_df['Time_min'][peak], work_df['Intensity'][peak], round(work_df['Time_min'][peak], 2), ha='left',
                     va='bottom')
    plt.show()


def process_cut(snr_df, snr, tail_cut_mode, side_cut, peaks_mult, cut_r, cut_l, half_window, show_baseline):
    if tail_cut_mode == "auto":
        base_calc = base_correction(snr_df, half_window=half_window, show_baseline=show_baseline)
        base_corr = base_calc.corrected_df
        peaks, _ = find_peaks(base_corr.to_numpy(), height=snr * peaks_mult)
        auto_peaks_df = pd.DataFrame({
            'Time_min': snr_df['Time_min'].iloc[peaks].to_numpy(),
            'snr_intensity': base_corr.iloc[peaks].to_numpy()}).reset_index(drop=True)

        return snr_df, peaks, auto_peaks_df

    elif tail_cut_mode == "manual":
        if side_cut == 'right':
            cut_df = manual_cut_by_time(snr_df, side='right', cut_time_right=cut_r)
        elif side_cut == 'left':
            cut_df = manual_cut_by_time(snr_df, side='left', cut_time_left=cut_l)
        elif side_cut == 'both':
            cut_df = manual_cut_by_time(snr_df, side='both', cut_time_left=cut_l, cut_time_right=cut_r)
        else:
            raise ValueError("side_cut должен быть left/right/both")
        base_calc_manual = base_correction(cut_df, half_window=half_window, show_baseline=show_baseline)
        base_corr_manual = base_calc_manual.corrected_df
        peaks_manual, _ = find_peaks(base_corr_manual.to_numpy(), height=snr * peaks_mult)
        manual_peaks_df = pd.DataFrame({
            'Time_min': cut_df['Time_min'].iloc[peaks_manual].to_numpy(),
            'snr_intensity': base_corr_manual.iloc[peaks_manual].to_numpy()}).reset_index(drop=True)

        return cut_df, peaks_manual, manual_peaks_df

    else:
        raise ValueError("tail_cut_mode может быть только auto или manual")


def show_compare_spectra(df_1, df_2, pks_1, pks_2, color1, color2, label1, label2, subspt):
    x1_col = df_1["Time_min"]
    x2_col = df_2["Time_min"]
    y1_col = df_1["Intensity"]
    y2_col = df_2["Intensity"]

    plt.figure(figsize=(12, 6))
    plt.plot(x1_col, y1_col, linewidth=1, color=color1, alpha=0.8, label=label1)
    plt.plot(x2_col, y2_col, linewidth=1, color=color2, alpha=0.8, label=label2)
    name = f"{label1} vs {label2}"

    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Intensity", fontsize=12)
    plt.title(name, fontsize=14, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    # Подписываем пики
    if subspt:
        for p in pks_1:
            x = df_1["Time_min"].iloc[p]
            y = df_1["Intensity"].iloc[p]
            plt.text(x, y, f"{x:.2f}", ha='left', va='bottom')
        for p in pks_2:
            x = df_2["Time_min"].iloc[p]
            y = df_2["Intensity"].iloc[p]
            plt.text(x, y, f"{x:.2f}", ha='left', va='bottom')
    plt.show()


def run_one(sample_file, blank_file, cfg, invert=False):
    data = cfg["data"]
    out = cfg["out"]
    proc = cfg["processing"]

    base_dir = data["base_dir"]
    sec_dir = data.get("sec_dir")

    out_dir = os.path.join(out["output_dir"])
    os.makedirs(out_dir, exist_ok=True)

    # Загружаем данные
    skip_rows = int(data.get("skip_rows", 2))

    sample_df, sample_name = dataloader(base_dir, sec_dir, sample_file, skiprows=skip_rows)
    sample_s = sample_df.sort_values('Time_min').reset_index(drop=True)
    blank_df, blank_name = dataloader(base_dir, sec_dir, blank_file, skiprows=skip_rows)
    blank_s = blank_df.sort_values('Time_min').reset_index(drop=True)
    # Предварительный просмотр исходной хроматограммы
    show_spectrum(sample_df, [], color='black', name=f'original {sample_name}', subsript=False)
    show_spectrum(blank_df, [], color='black', name=f'original {blank_name}', subsript=False)

    inx_tolerance = proc["tolerance"]["inx_tolerance"]
    half_window_tol = proc["tolerance"]["half_window"]
    show_baseline_tol = proc["tolerance"]["show_baseline"]
    #use_max_noise = bool(proc.get("use_max_noise"))
    use_max_noise = bool(proc["snr"]["use_max_noise"])
    height_percent = proc["snr"]["height_percent"]

    tol, snr_blank, snr_sample = estimate_tolerance(sample_s, blank_s, inx_tolerance, half_window_tol, height_percent,
                                                    use_max_noise)

    # Нормализация и Вычитание фона
    norm_sample = data_normalization(sample_s, blank_s, snr_blank, snr_sample, tolerance=tol, half_window=half_window_tol)
    substraction_df = original_form(norm_sample, sample_s, blank_s, half_window=half_window_tol)

    # Убираем шумы по snr
    subtraction_corrected = base_correction(substraction_df, half_window=half_window_tol, show_baseline=show_baseline_tol).corrected_df
    mask = (subtraction_corrected >= snr_sample).to_numpy()
    snr_df = substraction_df.loc[mask, ["Time_min", "Intensity"]].copy()
    snr_df.reset_index(drop=True, inplace=True)

    # Обрезка по производной (автоматическая)
    side_auto = proc["trim"]["side"]
    pct = proc["trim"]["pct"]
    min_run = proc["trim"]["min_run"]
    tail_cut_mode = proc["trim"]["tail_cut_mode"]

    auto_trimmed = tail_cut(snr_df['Time_min'].to_numpy(), snr_df['Intensity'].to_numpy(), pct, min_run, side_auto)

    # Построение спектра после вычитания и автоматической обрезки
    spec_name = f'{sample_name} - blank'

    peaks_mult = proc["peaks"]["peaks_mult"]
    half_window_bc = proc["base_correction"]["half_window"]
    show_baseline_bc = proc["base_correction"]["show_baseline"]

    base_corr_snr, _ = base_correction(snr_df, half_window=half_window_bc, show_baseline=show_baseline_bc)
    auto_peaks_plot, _ = find_peaks(base_corr_snr.to_numpy(), height=snr_sample * peaks_mult)

    show_spectrum(snr_df, auto_peaks_plot, color='violet', name=spec_name, subsript=False)
    spec_name2 = f'{sample_name} машинное удаление артифакта'
    show_spectrum(auto_trimmed, [], color='green', name=spec_name2, subsript=False)

    if tail_cut_mode == "auto":
        final_df, final_peaks_idx, final_peaks_df = process_cut(snr_df=auto_trimmed, snr=snr_sample,
                                                                tail_cut_mode="auto", side_cut=side_auto,
                                                                peaks_mult=peaks_mult, cut_r=None, cut_l=None,
                                                                half_window=half_window_bc, show_baseline=show_baseline_bc)
    elif tail_cut_mode == "manual":
        # Ручная обрезка и построение спектра
        manual_side = proc["trim"]["side"]
        cut_time_right = proc["trim"]["cut_time_right"]
        cut_time_left = proc["trim"]["cut_time_left"]

        final_df, final_peaks_idx, final_peaks_df = process_cut(snr_df=snr_df, snr=snr_sample, tail_cut_mode="manual",
                                                                side_cut=manual_side, peaks_mult=peaks_mult,
                                                                cut_r=cut_time_right, cut_l=cut_time_left,
                                                                half_window=half_window_bc, show_baseline=show_baseline_bc)
    else:
        raise ValueError("tail_cut_selection может быть только auto или manual")

    show_spectrum(final_df, final_peaks_idx, color='blue', name=f'final_{sample_name}', subsript=True)
    print(final_peaks_df)

    if invert:
        final_df = final_df.copy()
        final_df["Intensity"] = -final_df["Intensity"]

        final_peaks_df = final_peaks_df.copy()
        if "snr_intensity" in final_peaks_df.columns:
            final_peaks_df["snr_intensity"] = -final_peaks_df["snr_intensity"]

    return {
        "sample_file": sample_file,
        "sample_name": sample_name,
        "blank_name": blank_name,
        "snr": float(snr_sample),
        "tolerance": float(tol),
        "n_peaks": int(len(final_peaks_df)),
        "final_df": final_df,
        "peaks_idx": final_peaks_idx,
        "peaks": final_peaks_df}

Baselines = namedtuple('baselines', ['corrected_df', 'baseline_series'])

if __name__ == "__main__":
    print("Модуль treatment_gc предназначен для импорта из Main_old.py")