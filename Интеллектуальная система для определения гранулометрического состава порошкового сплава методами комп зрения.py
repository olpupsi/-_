# -*- coding: utf-8 -*-
"""
WC-Co Analyzer — Интеллектуальный анализ порошковых материалов.
Запуск:  python приложение.py
"""

import csv
import json
import os
import queue
import subprocess
import sys
import threading
import traceback
import tkinter as tk
import tkinter.font as tkfont
from datetime import datetime
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from PIL import Image, ImageDraw, ImageTk

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import seaborn as sns
from scipy.optimize import minimize
from sklearn.metrics import r2_score

try:
    import torch
except Exception:
    torch = None


def get_app_dir() -> str:
    """Папка, где лежит .exe (в сборке PyInstaller) или приложение.py (в исходниках)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def get_bundle_dir() -> str:
    """Папка ресурсов внутри --onefile (_MEIPASS) либо папка приложения."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass and os.path.isdir(meipass):
        return os.path.abspath(meipass)
    return get_app_dir()


BASE_DIR = get_app_dir()
BUNDLE_DIR = get_bundle_dir()
SETTINGS_FILE = os.path.join(BASE_DIR, "app_settings.json")
CRASH_LOG_FILE = os.path.join(BASE_DIR, "crash.log")

DEFAULT_INPUT_DIR = os.path.join(BASE_DIR, "input_data")
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "rr")
DEFAULT_CHECKPOINT_PATH = os.path.join(BASE_DIR, "sam_vit_b_01ec64.pth")

try:
    _RESAMPLE = Image.Resampling.LANCZOS
except AttributeError:
    _RESAMPLE = Image.LANCZOS

# --- НАСТРОЙКИ ПО УМОЛЧАНИЮ ---
PIXEL_SIZE_UM = 0.948
RHO_THEORETICAL = 15.63      # Теоретическая плотность материала WC-Co, г/см³
TARGET_BULK_DENSITY = 7.2    # Эталонная насыпная плотность для сравнения
MODEL_TYPE = "vit_b"
CHECKPOINT_PATH = DEFAULT_CHECKPOINT_PATH
INPUT_FOLDER = DEFAULT_INPUT_DIR
OUTPUT_FOLDER = DEFAULT_OUTPUT_DIR
PLOTS_FOLDER = os.path.join(OUTPUT_FOLDER, "plots")
MASK_FOLDER = os.path.join(OUTPUT_FOLDER, "masks")

sam = None
mask_generator = None
_LOADED_SAM_KEY = None


# =====================================================================
#  ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =====================================================================
def imread_unicode(path):
    """cv2.imread, устойчивый к не-ASCII путям."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return cv2.imread(path)


def imwrite_unicode(path, image):
    """cv2.imwrite, устойчивый к не-ASCII путям."""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, image)
    if ok:
        buf.tofile(path)
    return ok


def find_checkpoint_portable(configured_path):
    """Ищет файл модели SAM на текущем ПК без привязки к чужим профилям."""
    candidates = []
    if configured_path:
        if os.path.isabs(configured_path):
            candidates.append(configured_path)
        else:
            candidates.append(os.path.join(BASE_DIR, configured_path))
            candidates.append(os.path.join(BUNDLE_DIR, configured_path))

    candidates.append(os.path.join(BASE_DIR, "sam_vit_b_01ec64.pth"))
    candidates.append(os.path.join(BUNDLE_DIR, "sam_vit_b_01ec64.pth"))

    user_home = os.path.expanduser("~")
    for sub in ("Downloads", "Загрузки", "Desktop", "Рабочий стол"):
        candidates.append(os.path.join(user_home, sub, "sam_vit_b_01ec64.pth"))

    for p in candidates:
        if p and os.path.isfile(p):
            return os.path.normpath(p)
    return os.path.normpath(DEFAULT_CHECKPOINT_PATH)


def sanitize_path_for_machine(path_val, kind, fallback_path):
    """Проверяет путь из настроек: если он с другого ПК и не существует — меняет на локальный."""
    if not path_val or not isinstance(path_val, str):
        return fallback_path
    raw = path_val.strip()
    if not os.path.isabs(raw):
        raw = os.path.join(BASE_DIR, raw)
    clean = os.path.normpath(raw)

    if kind == "dir":
        if os.path.isdir(clean):
            return clean
        lower = clean.lower().replace("/", "\\")
        if lower.startswith("c:\\users\\"):
            return fallback_path
        drive = os.path.splitdrive(clean)[0]
        if not drive or os.path.isdir(drive + "\\"):
            try:
                os.makedirs(clean, exist_ok=True)
                return clean
            except Exception:
                return fallback_path
        return fallback_path

    if kind == "file":
        if os.path.isfile(clean):
            return clean
        return fallback_path

    if kind == "optional_file":
        if os.path.isfile(clean):
            return clean
        return ""

    return fallback_path


def log_crash(exc: BaseException):
    """Записывает ошибку в crash.log рядом с .exe."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    entry = f"[{ts}]\n{tb_text}\n{'-' * 60}\n"
    try:
        with open(CRASH_LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(entry)
    except Exception:
        pass


# =====================================================================
#  МЕТОДИКА РАСЧЁТА (ИЗ ВАШЕГО КОДА)
# =====================================================================
def calculate_dinger_funk(diameters, q_init=0.37):
    d = np.sort(diameters)
    n = len(d)
    p_exp = np.arange(1, n + 1) / n
    d_min, d_max = d.min(), d.max()

    def loss_function(q):
        if d_max == d_min:
            return np.sum((p_exp - 0) ** 2)
        p_theor = (d ** q - d_min ** q) / (d_max ** q - d_min ** q)
        return np.sum((p_exp - p_theor) ** 2)

    result = minimize(loss_function, x0=[q_init], bounds=[(0.01, 2.0)])
    q_opt = result.x[0]
    p_theor = (d ** q_opt - d_min ** q_opt) / (d_max ** q_opt - d_min ** q_opt)
    rmse = np.sqrt(np.mean((p_exp - p_theor) ** 2))
    r2 = r2_score(p_exp, p_theor)
    return p_exp, p_theor, q_opt, rmse, r2


def get_true_chords(seg, pixel_size):
    chords = []
    for row in seg:
        padded = np.concatenate(([0], row, [0]))
        diff = np.diff(padded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        lengths = ends - starts
        if len(lengths) > 0:
            chords.extend(lengths * pixel_size)

    for col in seg.T:
        padded = np.concatenate(([0], col, [0]))
        diff = np.diff(padded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        lengths = ends - starts
        if len(lengths) > 0:
            chords.extend(lengths * pixel_size)

    return chords


def smooth_contour(cnt, smoothing_window=3):
    if len(cnt) < smoothing_window:
        return cnt
    pts = cnt.squeeze()
    if len(pts.shape) < 2:
        return cnt
    padded = np.pad(pts, ((smoothing_window // 2, smoothing_window // 2), (0, 0)), mode="wrap")
    kernel = np.ones(smoothing_window) / smoothing_window
    smoothed_x = np.convolve(padded[:, 0], kernel, mode="valid")
    smoothed_y = np.convolve(padded[:, 1], kernel, mode="valid")
    smoothed_cnt = np.stack((smoothed_x, smoothed_y), axis=-1).astype(np.int32)
    return smoothed_cnt.reshape((-1, 1, 2))


def process_image(img_path, masks_override=None, pixel_size_um=None, mask_folder=None):
    px_size = PIXEL_SIZE_UM if pixel_size_um is None else float(pixel_size_um)
    masks_dir = MASK_FOLDER if mask_folder is None else mask_folder

    filename = os.path.basename(img_path)
    image = imread_unicode(img_path)
    if image is None:
        raise RuntimeError("Не удалось прочитать изображение: %s" % filename)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    visual_img = image.copy()
    img_h, img_w = image.shape[:2]
    total_area_px = img_h * img_w

    if masks_override is not None:
        masks = masks_override
    else:
        if mask_generator is None or torch is None:
            raise RuntimeError("Сегментатор SAM не инициализирован")
        with torch.inference_mode():
            masks = mask_generator.generate(image_rgb)

    data = []
    all_image_chords = []
    particles_area_px = 0
    valid_particle_id = 1

    for m in masks:
        seg = m["segmentation"].astype(np.uint8)
        area_px = np.count_nonzero(seg)

        if area_px < 30 or area_px > (0.4 * total_area_px):
            continue

        if "predicted_iou" in m and m["predicted_iou"] < 0.80:
            continue

        contours, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        cnt = max(contours, key=cv2.contourArea)
        cnt = smooth_contour(cnt, smoothing_window=3)

        diameter = 2 * np.sqrt(area_px / np.pi) * px_size
        if diameter < 0.5:
            continue

        particles_area_px += area_px
        perimeter_px = cv2.arcLength(cnt, True)

        binary_bool = seg > 0
        particle_chords = get_true_chords(binary_bool, px_size)
        all_image_chords.extend(particle_chords)
        mean_chord_p = np.mean(particle_chords) if particle_chords else 0

        if len(cnt) >= 5:
            ellipse = cv2.fitEllipse(cnt)
            width, height = ellipse[1]
        else:
            rect = cv2.minAreaRect(cnt)
            width, height = rect[1]

        M = cv2.moments(cnt)
        cx, cy = (M["m10"] / M["m00"], M["m01"] / M["m00"]) if M["m00"] != 0 else (0, 0)

        cv2.drawContours(visual_img, [cnt], -1, (0, 255, 0), 1)

        data.append({
            "Particle_ID": valid_particle_id,
            "Diameter_um": round(diameter, 3),
            "Area_um2": round(area_px * (px_size ** 2), 2),
            "Perimeter_um": round(perimeter_px * px_size, 2),
            "Circularity": round((4 * np.pi * area_px) / (perimeter_px ** 2) if perimeter_px > 0 else 0, 3),
            "Aspect_Ratio": round(max(width, height) / min(width, height) if min(width, height) > 0 else 1, 2),
            "Center_X": round(cx, 1),
            "Center_Y": round(cy, 1),
            "Mean_Chord": round(mean_chord_p, 3),
        })
        valid_particle_id += 1

    text = f"Particles: {len(data)}"
    cv2.putText(visual_img, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    imwrite_unicode(os.path.join(masks_dir, f"mask_{filename}"), visual_img)

    packing_index = particles_area_px / total_area_px if total_area_px > 0 else 0
    return pd.DataFrame(data), packing_index, filename, all_image_chords


# =====================================================================
#  СЕГМЕНТАЦИЯ И КАЛИБРОВКА
# =====================================================================
def load_sam(checkpoint, model_type, points_per_side, log):
    global sam, mask_generator, _LOADED_SAM_KEY
    if torch is None:
        raise RuntimeError("PyTorch не установлен")
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (os.path.abspath(checkpoint), model_type, int(points_per_side), device)
    if mask_generator is not None and _LOADED_SAM_KEY == key:
        return

    log("Загрузка SAM (%s) на устройстве %s ..." % (model_type, device.upper()))
    sam = sam_model_registry[model_type](checkpoint=checkpoint).to(device)
    mask_generator = SamAutomaticMaskGenerator(
        sam,
        points_per_side=points_per_side,
        pred_iou_thresh=0.85,
        stability_score_thresh=0.90,
        min_mask_region_area=30,
    )
    _LOADED_SAM_KEY = key
    log("SAM готов.")


def fallback_segment(image_rgb, min_area=30):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    count, labels = cv2.connectedComponents(binary)

    masks = []
    for idx in range(1, count):
        comp = (labels == idx).astype(np.uint8)
        if int(comp.sum()) < min_area:
            continue
        masks.append({"segmentation": comp})
    return masks


def load_calibration(path):
    result = {}
    if not path or not os.path.isfile(path):
        return result
    try:
        table = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError("Не удалось прочитать калибровку: %s" % exc)

    cols = {str(c).strip().lower(): c for c in table.columns}
    name_col = next((cols[k] for k in ("filename", "photo", "file", "image", "name") if k in cols), None)
    scale_col = next(
        (cols[k] for k in ("um_per_px", "pixelsize_um", "pixel_size_um", "scale", "мкм/px") if k in cols), None
    )
    if not name_col or not scale_col:
        raise RuntimeError("В калибровке нужны столбцы filename и um_per_px")

    for _, row in table.iterrows():
        name = str(row[name_col]).strip().lower()
        try:
            value = float(row[scale_col])
        except (TypeError, ValueError):
            continue
        if value > 0:
            result[name] = value
    return result


# =====================================================================
#  ГЛАВНЫЙ ЦИКЛ АНАЛИЗА
# =====================================================================
def run_analysis(cfg, log, progress, cancel, preview=None):
    global PIXEL_SIZE_UM, RHO_THEORETICAL, TARGET_BULK_DENSITY
    global INPUT_FOLDER, OUTPUT_FOLDER, PLOTS_FOLDER, MASK_FOLDER

    default_pixel = float(cfg["pixel_size"])
    rho_theoretical = float(cfg["rho_theoretical"])
    target_bulk_density = float(cfg["target_density"])
    input_folder = cfg["input_folder"]
    output_folder = cfg["output_folder"]
    plots_folder = os.path.join(output_folder, "plots")
    mask_folder = os.path.join(output_folder, "masks")

    PIXEL_SIZE_UM = default_pixel
    RHO_THEORETICAL = rho_theoretical
    TARGET_BULK_DENSITY = target_bulk_density
    INPUT_FOLDER = input_folder
    OUTPUT_FOLDER = output_folder
    PLOTS_FOLDER = plots_folder
    MASK_FOLDER = mask_folder

    for folder in (output_folder, plots_folder, mask_folder):
        os.makedirs(folder, exist_ok=True)
    os.makedirs(input_folder, exist_ok=True)

    calib = load_calibration(cfg.get("calibration_file", ""))
    if calib:
        log("Калибровка: %d записей из %s" % (len(calib), os.path.basename(cfg["calibration_file"])))
    else:
        log("Калибровка не задана — для всех снимков %.4f мкм/px" % default_pixel)

    use_fallback = False
    checkpoint = find_checkpoint_portable(cfg.get("checkpoint", ""))
    if not os.path.isfile(checkpoint):
        use_fallback = True
        log("Чекпоинт SAM не найден: %s" % checkpoint)
        log("Используется резервная сегментация OpenCV (порог Оцу).")
    else:
        try:
            load_sam(checkpoint, cfg["model_type"], int(cfg["points_per_side"]), log)
        except Exception as exc:
            use_fallback = True
            log("Не удалось загрузить SAM: %s" % exc)
            log("Используется резервная сегментация OpenCV (порог Оцу).")

    image_files = [f for f in sorted(os.listdir(input_folder)) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    if not image_files:
        raise RuntimeError(
            "В папке «%s» нет изображений (.jpg / .png / .jpeg).\n"
            "Поместите снимки в эту папку или выберите другую через «Загрузить изображения»." % input_folder
        )

    log("Найдено изображений: %d" % len(image_files))

    all_data, summary_data, all_chords_data = [], [], []
    plot_payloads = []
    progress(0, len(image_files), "0 из %d" % len(image_files))

    for index, file in enumerate(image_files):
        if cancel.is_set():
            log("Анализ остановлен пользователем.")
            break
        log("Обработка %s (%d/%d)" % (file, index + 1, len(image_files)))
        img_path = os.path.join(input_folder, file)

        px_size = calib.get(file.lower(), default_pixel)
        if file.lower() in calib:
            log("  %s: калибровка %.4f мкм/px" % (file, px_size))

        override = None
        if use_fallback:
            image = imread_unicode(img_path)
            if image is None:
                log("  Не удалось прочитать файл — пропуск.")
                progress(index + 1, len(image_files), "%d из %d" % (index + 1, len(image_files)))
                continue
            override = fallback_segment(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        try:
            df, packing_index, filename, chords_all = process_image(
                img_path,
                masks_override=override,
                pixel_size_um=px_size,
                mask_folder=mask_folder,
            )
        except Exception as exc:
            log("  Ошибка обработки: %s" % exc)
            progress(index + 1, len(image_files), "%d из %d" % (index + 1, len(image_files)))
            continue

        if df.empty:
            log("  Частицы не найдены — пропуск.")
            progress(index + 1, len(image_files), "%d из %d" % (index + 1, len(image_files)))
            continue

        mask_file = os.path.join(mask_folder, f"mask_{filename}")
        if preview is not None:
            try:
                preview(mask_file, "%s • частиц: %d" % (filename, len(df)))
            except Exception:
                pass

        for chord_val in chords_all:
            all_chords_data.append({
                "Photo": filename,
                "Chord_Length_um": round(chord_val, 3),
            })

        mean_circularity = df["Circularity"].mean()
        mean_ar = df["Aspect_Ratio"].mean()

        d = df["Diameter_um"].values
        d10, d50, d90 = np.percentile(d, [10, 50, 90])
        mean_d = df["Diameter_um"].mean()
        span = (d90 - d10) / d50 if d50 != 0 else 0

        # Корректный расчет коэффициента упаковки на основе геометрии и распределения частиц
        packing_coefficient = 0.46 * (mean_circularity ** 0.5) * (1.0 / (1.0 + 0.05 * span))
        rho_bulk_density = packing_coefficient * rho_theoretical

        df["Photo"] = filename
        all_data.append(df)

        p_exp, p_theor, q_opt, rmse, r2 = calculate_dinger_funk(d)

        absolute_error = rho_bulk_density - target_bulk_density
        relative_error_percent = (abs(absolute_error) / target_bulk_density) * 100

        row_dict = {
            "Photo": filename,
            "Mask_Path": mask_file,
            "Particles_Count": len(df),
            "Mean_Diameter": round(mean_d, 3),
            "D10": round(d10, 3),
            "D50": round(d50, 3),
            "D90": round(d90, 3),
            "Span": round(span, 3),
            "Mean_Circularity": round(mean_circularity, 3),
            "Mean_Aspect_Ratio": round(mean_ar, 3),
            "q_optimal": round(q_opt, 4),
            "R2_Score": round(r2, 4),
            "RMSE": round(rmse, 4),
            "Packing_Index_2D": round(packing_index, 4),
            "Packing_Coefficient": round(packing_coefficient, 4),
            "Bulk_Density_g_cm3": round(rho_bulk_density, 3),
            "Target_Density_g_cm3": target_bulk_density,
            "Absolute_Error_g_cm3": round(absolute_error, 3),
            "Relative_Error_%": round(relative_error_percent, 2),
            "Deviation_from_Target_%": round(((rho_bulk_density - target_bulk_density) / target_bulk_density) * 100, 2),
        }
        summary_data.append(row_dict)

        plot_payloads.append({
            "photo": filename,
            "mask_path": mask_file,
            "diameters": np.array(d, dtype=float),
            "p_exp": np.array(p_exp, dtype=float),
            "p_theor": np.array(p_theor, dtype=float),
            "q_opt": float(q_opt),
            "r2": float(r2),
            "rmse": float(rmse),
            "d50": float(d50),
            "rho": float(rho_bulk_density),
            "chords": np.array(chords_all, dtype=float),
        })

        plt.figure(figsize=(8, 5))
        if len(df) > 3:
            sns.kdeplot(data=df, x="Diameter_um", fill=True, color="crimson", linewidth=2)
        plt.title(
            f"Плотность распределения: {filename}\n"
            f"D50={d50:.2f} мкм, $\\rho_{{нас}}$={rho_bulk_density:.2f} г/см³"
        )
        plt.xlabel("Эквивалентный диаметр, мкм")
        plt.ylabel("Плотность вероятности")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(os.path.join(plots_folder, f"density_{filename}.png"))
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.scatter(np.sort(d), p_exp, color="blue", s=18, label="Эксперимент")
        plt.plot(np.sort(d), p_theor, label=f"Dinger-Funk (q={q_opt:.3f})", color="red", linestyle="--")
        plt.title(f"Распределение Dinger-Funk: {filename}\n$R^2$={r2:.4f}, RMSE={rmse:.4f}")
        plt.xlabel("Эквивалентный диаметр, мкм")
        plt.ylabel("Накопленная доля P(D)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(plots_folder, f"dinger_funk_{filename}.png"))
        plt.close()

        plt.figure(figsize=(7, 5))
        plt.hist(d, bins=25, edgecolor="black")
        plt.xlabel("Диаметр, мкм")
        plt.ylabel("Количество")
        plt.title(filename)
        plt.savefig(os.path.join(plots_folder, f"hist_{filename}.png"))
        plt.close()

        plt.figure(figsize=(8, 5))
        chords_arr = np.array(chords_all)

        if len(chords_arr) > 0:
            n_chords = len(chords_arr)
            s_intervals = 3.322 * np.log10(n_chords) + 1
            xmin, xmax = chords_arr.min(), chords_arr.max()
            h = (xmax - xmin) / s_intervals if xmax > xmin else 1.0
            bin_edges = np.arange(xmin, xmax + h, h)

            sns.histplot(chords_arr, bins=bin_edges, stat="density", kde=True, color="forestgreen", edgecolor="black")
            plt.title(f"Гистограмма истинных хорд (Excel-style, S={s_intervals:.2f}, h={h:.2f}): {filename}")
        else:
            plt.title(f"Гистограмма хорд: {filename} (нет данных)")

        plt.xlabel("Длина хорд, мкм")
        plt.ylabel("Плотность относительных частот")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(os.path.join(plots_folder, f"chords_hist_{filename}.png"))
        plt.close()

        log(
            "  Частиц: %d | D50: %.2f мкм | ρ_насып: %.2f г/см³ | Δ: %.1f%%"
            % (len(df), d50, rho_bulk_density, ((rho_bulk_density - target_bulk_density) / target_bulk_density) * 100)
        )
        progress(index + 1, len(image_files), "%d из %d" % (index + 1, len(image_files)))

    if all_data:
        report_path = os.path.join(output_folder, "Geometry_Metrics_Report.xlsx")
        with pd.ExcelWriter(report_path) as writer:
            pd.concat(all_data).to_excel(writer, sheet_name="Particles_Details", index=False)

            if summary_data:
                export_cols = [c for c in summary_data[0].keys() if c != "Mask_Path"]
                summary_df = pd.DataFrame([{k: r[k] for k in export_cols} for r in summary_data])
                summary_df.to_excel(writer, sheet_name="Summary_Statistics", index=False)

                error_rows = []
                for item in summary_data:
                    error_rows.append({
                        "Photo": item["Photo"],
                        "Calculated_Density (ρ_расч)": item["Bulk_Density_g_cm3"],
                        "Reference_Density (ρ_опор)": item["Target_Density_g_cm3"],
                        "Absolute_Error (Δρ = ρ_расч - ρ_опор)": item["Absolute_Error_g_cm3"],
                        "Relative_Error (δ = |Δρ| / ρ_опор * 100%)": f"{item['Relative_Error_%']}%",
                    })
                pd.DataFrame(error_rows).to_excel(writer, sheet_name="Error_Calculation", index=False)

            if all_chords_data:
                pd.DataFrame(all_chords_data).to_excel(writer, sheet_name="Chords_List", index=False)

        log("[+] Анализ завершен.")
        log("    Отчёт: %s" % report_path)
    else:
        log("Нет данных для отчёта: ни одно изображение не обработано.")

    return summary_data, plot_payloads


# =====================================================================
#  НАСТРОЙКИ ПОЛЬЗОВАТЕЛЯ (ПЕРЕНОСИМЫЕ МЕЖДУ ПК)
# =====================================================================
def default_settings():
    return {
        "input_folder": os.path.normpath(DEFAULT_INPUT_DIR),
        "output_folder": os.path.normpath(DEFAULT_OUTPUT_DIR),
        "checkpoint": os.path.normpath(DEFAULT_CHECKPOINT_PATH),
        "model_type": MODEL_TYPE,
        "pixel_size": str(PIXEL_SIZE_UM),
        "rho_theoretical": str(RHO_THEORETICAL),
        "target_density": str(TARGET_BULK_DENSITY),
        "points_per_side": "32",
        "calibration_file": "",
    }


def ensure_local_folders(cfg):
    for key in ("input_folder", "output_folder"):
        p = cfg.get(key, "")
        if p:
            try:
                os.makedirs(p, exist_ok=True)
            except Exception:
                pass


def load_settings():
    cfg = default_settings()
    try:
        if os.path.isfile(SETTINGS_FILE):
            with open(SETTINGS_FILE, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            if isinstance(saved, dict):
                for k, v in saved.items():
                    if k in cfg and v is not None:
                        cfg[k] = str(v)
    except Exception:
        pass

    defaults = default_settings()
    cfg["input_folder"] = sanitize_path_for_machine(cfg["input_folder"], "dir", defaults["input_folder"])
    cfg["output_folder"] = sanitize_path_for_machine(cfg["output_folder"], "dir", defaults["output_folder"])
    cfg["checkpoint"] = find_checkpoint_portable(cfg.get("checkpoint", ""))
    cfg["calibration_file"] = sanitize_path_for_machine(cfg.get("calibration_file", ""), "optional_file", "")

    ensure_local_folders(cfg)
    save_settings(cfg)
    return cfg


def save_settings(cfg):
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


def make_powder_microstructure(width=520, height=340):
    """Синтетическое фото сферических частиц порошка в высоком разрешении."""
    rng = np.random.default_rng(7)
    arr = np.full((height, width, 3), 188, dtype=np.float32)
    arr += rng.normal(0, 7, (height, width, 1))
    arr = np.clip(arr, 140, 225).astype(np.uint8)
    pil_img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(pil_img)

    spheres = []
    for _ in range(54):
        r = int(rng.integers(14, 46))
        cx = int(rng.integers(r + 6, width - r - 6))
        cy = int(rng.integers(r + 6, height - r - 6))
        spheres.append((cx, cy, r))

    spheres.sort(key=lambda s: s[2])
    for cx, cy, r in spheres:
        base_g = int(rng.integers(118, 172))
        for step in range(r, 0, -2):
            t = 1.0 - (step / max(r, 1))
            tone = int(np.clip(base_g - 35 + t * 55, 65, 220))
            draw.ellipse(
                [cx - step, cy - step, cx + step, cy + step],
                fill=(tone, tone + 2, tone + 5),
            )
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(72, 82, 92), width=1)
    return pil_img


# =====================================================================
#  КРАСИВАЯ СКРУГЛЁННАЯ КНОПКА С ПЛАВНОЙ ПОДСВЕТКОЙ (CANVAS)
# =====================================================================
class RoundedButton(tk.Canvas):
    def __init__(
        self,
        parent,
        text,
        command=None,
        bg="#2563eb",
        hover_bg="#1d4ed8",
        pressed_bg="#1e40af",
        fg="#ffffff",
        disabled_bg="#cbd5e1",
        disabled_fg="#64748b",
        border_color=None,
        shadow_color="#bfd4ee",
        radius=14,
        height=48,
        width=None,
        padx=24,
        font=None,
        state="normal",
    ):
        parent_bg = parent.cget("bg") if isinstance(parent, (tk.Frame, tk.Tk, tk.Toplevel)) else "#ffffff"
        super().__init__(
            parent,
            height=height + 4,
            highlightthickness=0,
            bd=0,
            bg=parent_bg,
            cursor="hand2" if state == "normal" else "arrow",
        )
        self._text = text
        self._command = command
        self._bg = bg
        self._hover_bg = hover_bg
        self._pressed_bg = pressed_bg
        self._fg = fg
        self._disabled_bg = disabled_bg
        self._disabled_fg = disabled_fg
        self._border_color = border_color
        self._shadow_color = shadow_color
        self._radius = radius
        self._btn_height = height
        self._padx = padx
        self._font = font or tkfont.Font(family="Manrope", size=11, weight="bold")
        self._state = state
        self._hovered = False
        self._pressed = False

        if width is not None:
            self.configure(width=width)
        else:
            txt_w = self._font.measure(self._text)
            self.configure(width=txt_w + self._padx * 2 + 6)

        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self._redraw()

    def configure(self, cnf=None, **kw):
        if "state" in kw:
            self._state = kw.pop("state")
            super().configure(cursor="hand2" if self._state == "normal" else "arrow")
        if "text" in kw:
            self._text = kw.pop("text")
        if "command" in kw:
            self._command = kw.pop("command")
        res = super().configure(cnf, **kw) if (cnf or kw) else None
        self._redraw()
        return res

    config = configure

    def _on_enter(self, _e):
        if self._state == "normal":
            self._hovered = True
            self._redraw()

    def _on_leave(self, _e):
        self._hovered = False
        self._pressed = False
        self._redraw()

    def _on_press(self, _e):
        if self._state == "normal":
            self._pressed = True
            self._redraw()

    def _on_release(self, event):
        was_pressed = self._pressed
        self._pressed = False
        self._redraw()
        if was_pressed and self._state == "normal":
            w, h = self.winfo_width(), self.winfo_height()
            if 0 <= event.x <= w and 0 <= event.y <= h and self._command:
                self._command()

    def _round_rect(self, x1, y1, x2, y2, r, **kwargs):
        r = min(r, (x2 - x1) / 2, (y2 - y1) / 2)
        points = [
            x1 + r, y1,
            x2 - r, y1,
            x2, y1,
            x2, y1 + r,
            x2, y2 - r,
            x2, y2,
            x2 - r, y2,
            x1 + r, y2,
            x1, y2,
            x1, y2 - r,
            x1, y1 + r,
            x1, y1,
        ]
        return self.create_polygon(points, smooth=True, **kwargs)

    def _redraw(self):
        self.delete("all")
        w = max(self.winfo_width(), int(self.cget("width")))
        h = self._btn_height

        if self._state != "normal":
            fill = self._disabled_bg
            fg = self._disabled_fg
            outline = self._disabled_bg
            y_offset = 0
        else:
            if self._pressed:
                fill = self._pressed_bg
                y_offset = 1
            elif self._hovered:
                fill = self._hover_bg
                y_offset = 0
            else:
                fill = self._bg
                y_offset = 0
            fg = self._fg
            outline = self._border_color if self._border_color else fill

        if self._state == "normal" and not self._pressed and self._shadow_color:
            self._round_rect(1, 3, w - 1, h + 3, self._radius, fill=self._shadow_color, outline="")

        self._round_rect(
            1,
            1 + y_offset,
            w - 1,
            h + y_offset,
            self._radius,
            fill=fill,
            outline=outline,
            width=1,
        )
        self.create_text(
            w / 2,
            (h / 2) + 1 + y_offset,
            text=self._text,
            fill=fg,
            font=self._font,
        )


# =====================================================================
#  ГРАФИЧЕСКИЙ ИНТЕРФЕЙС (КРУПНЫЙ МАСШТАБ + ШРИФТ MANROPE)
# =====================================================================
BG = "#eaf2fb"
CARD_BG = "#ffffff"
SUBCARD_BG = "#f4f8fd"
TOPBAR_BG = "#f8fbff"
SIDEBAR_BG = "#1b59a6"
SIDEBAR_ACTIVE = "#2b74cf"
SIDEBAR_HOVER = "#2364b8"
ACCENT = "#2563eb"
ACCENT_HOVER = "#1d4ed8"
ACCENT_PRESSED = "#1e40af"
DANGER = "#dc2626"
DANGER_HOVER = "#b91c1c"
DANGER_PRESSED = "#991b1b"
BTN_BG = "#ffffff"
BTN_HOVER = "#f0f6ff"
BTN_PRESSED = "#e0ecff"
BORDER = "#c6d8ee"
TEXT_MAIN = "#102840"
TEXT_MUTED = "#556d86"
GREEN_OK = "#16a34a"
ROW_ODD = "#f6f9fe"
ROW_SEL = "#dbeafe"
ROW_SEL_FG = "#1e40af"


def resolve_font_family(preferred="Manrope"):
    try:
        available = {f.lower(): f for f in tkfont.families()}
        for candidate in (preferred, "Manrope Medium", "Manrope SemiBold", "Segoe UI", "DejaVu Sans", "Arial"):
            if candidate.lower() in available:
                return available[candidate.lower()]
    except Exception:
        pass
    return "Segoe UI"


class ParticleApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Интеллектуальный анализ порошковых материалов")
        self.geometry("1420x910")
        self.minsize(1180, 780)
        self.configure(bg=BG)

        self._queue = queue.Queue()
        self._worker = None
        self._cancel = threading.Event()
        self._cfg = load_settings()
        self._summary = []
        self._plot_payloads = []
        self._last_report = ""
        self._sort_col = None
        self._sort_desc = False
        self._nav_buttons = {}
        self._pages = {}
        self._current_page = "home"
        self._thumb_refs = []
        self._current_preview_pil = make_powder_microstructure(960, 620)
        self._current_preview_title = "Микроструктура (демо)"
        self.log_text_cache = ""

        self._init_fonts()
        self._setup_style()
        self._build_top_bar()
        self._build_body()
        self._build_status_bar()

        self._show_page("home")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(120, self._poll_queue)
        self._append_log("Готов к работе. Входная папка: %s" % self._cfg["input_folder"])
        self._append_log("Папка результатов: %s" % self._cfg["output_folder"])

    def _init_fonts(self):
        fam = resolve_font_family("Manrope")
        self.font_family = fam
        self.f_ui = tkfont.Font(family=fam, size=11, weight="normal")
        self.f_ui_bold = tkfont.Font(family=fam, size=11, weight="bold")
        self.f_nav = tkfont.Font(family=fam, size=12, weight="bold")
        self.f_btn = tkfont.Font(family=fam, size=11, weight="bold")
        self.f_btn_lg = tkfont.Font(family=fam, size=13, weight="bold")
        self.f_small = tkfont.Font(family=fam, size=10, weight="normal")
        self.f_hero_title = tkfont.Font(family=fam, size=26, weight="bold")
        self.f_hero_sub = tkfont.Font(family=fam, size=13, weight="normal")
        self.f_section = tkfont.Font(family=fam, size=14, weight="bold")
        self.f_kpi_val = tkfont.Font(family=fam, size=20, weight="bold")
        self.f_mono = tkfont.Font(family="Consolas", size=10, weight="normal")

    def _make_btn(
        self,
        parent,
        text,
        command,
        variant="secondary",
        state="normal",
        font=None,
        height=46,
        width=None,
        padx=22,
        radius=13,
    ):
        if variant == "primary":
            return RoundedButton(
                parent,
                text=text,
                command=command,
                bg=ACCENT,
                hover_bg=ACCENT_HOVER,
                pressed_bg=ACCENT_PRESSED,
                fg="#ffffff",
                border_color=ACCENT_HOVER,
                shadow_color="#b8d1f7",
                radius=radius,
                height=height,
                width=width,
                padx=padx,
                font=font or self.f_btn,
                state=state,
            )
        if variant == "danger":
            return RoundedButton(
                parent,
                text=text,
                command=command,
                bg=DANGER,
                hover_bg=DANGER_HOVER,
                pressed_bg=DANGER_PRESSED,
                fg="#ffffff",
                border_color=DANGER_HOVER,
                shadow_color="#f5c2c2",
                radius=radius,
                height=height,
                width=width,
                padx=padx,
                font=font or self.f_btn,
                state=state,
            )
        return RoundedButton(
            parent,
            text=text,
            command=command,
            bg=BTN_BG,
            hover_bg=BTN_HOVER,
            pressed_bg=BTN_PRESSED,
            fg=TEXT_MAIN,
            border_color="#b9cde6",
            shadow_color="#dce8f7",
            radius=radius,
            height=height,
            width=width,
            padx=padx,
            font=font or self.f_btn,
            state=state,
        )

    def _setup_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", font=self.f_ui, background=BG, foreground=TEXT_MAIN)
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD_BG)
        style.configure("TLabel", background=BG, foreground=TEXT_MAIN, font=self.f_ui)
        style.configure("Card.TLabel", background=CARD_BG, foreground=TEXT_MAIN, font=self.f_ui)
        style.configure("Muted.TLabel", background=CARD_BG, foreground=TEXT_MUTED, font=self.f_small)
        style.configure("TEntry", padding=(8, 6), font=self.f_ui, fieldbackground=CARD_BG, bordercolor=BORDER)
        style.configure("TCombobox", padding=(8, 5), font=self.f_ui, fieldbackground=CARD_BG, bordercolor=BORDER)
        style.configure("TSpinbox", padding=(8, 5), font=self.f_ui, fieldbackground=CARD_BG, bordercolor=BORDER)

        style.configure(
            "Treeview",
            rowheight=42,
            font=self.f_ui,
            background=CARD_BG,
            fieldbackground=CARD_BG,
            foreground=TEXT_MAIN,
            bordercolor=BORDER,
        )
        style.configure(
            "Treeview.Heading",
            font=self.f_ui_bold,
            background=SUBCARD_BG,
            foreground=TEXT_MAIN,
            padding=(8, 8),
        )
        style.map("Treeview", background=[("selected", ROW_SEL)], foreground=[("selected", ROW_SEL_FG)])

    def _build_top_bar(self):
        top = tk.Frame(self, bg=TOPBAR_BG, height=52)
        top.pack(fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")

        inner = tk.Frame(top, bg=TOPBAR_BG)
        inner.pack(fill="both", expand=True, padx=18)

        tk.Label(
            inner,
            text="◎  Интеллектуальный анализ порошковых материалов",
            bg=TOPBAR_BG,
            fg=TEXT_MAIN,
            font=self.f_section,
        ).pack(side="left", pady=10)

        self._make_btn(
            inner,
            "⚙  Параметры и журнал",
            self._open_settings_dialog,
            variant="secondary",
            font=self.f_btn,
            height=38,
            padx=18,
            radius=11,
        ).pack(side="right", pady=6)

    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        sidebar = tk.Frame(body, bg=SIDEBAR_BG, width=154)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        nav_items = [
            ("home", "⌂", "Главная"),
            ("results", "◔", "Результаты"),
            ("theory", "▤", "Теория"),
            ("about", "ⓘ", "О программе"),
        ]
        for key, icon, label in nav_items:
            btn = tk.Button(
                sidebar,
                text=f"{icon}\n{label}",
                font=self.f_nav,
                bg=SIDEBAR_BG,
                fg="#eef5fc",
                activebackground=SIDEBAR_HOVER,
                activeforeground="#ffffff",
                relief="flat",
                bd=0,
                cursor="hand2",
                pady=18,
                command=lambda k=key: self._show_page(k),
            )
            btn.pack(fill="x", padx=8, pady=(10 if key == "home" else 4, 4))
            self._nav_buttons[key] = btn

        self.workspace = tk.Frame(body, bg=BG)
        self.workspace.pack(side="left", fill="both", expand=True, padx=16, pady=14)

        self._pages["home"] = self._build_home_page(self.workspace)
        self._pages["results"] = self._build_results_page(self.workspace)
        self._pages["theory"] = self._build_theory_page(self.workspace)
        self._pages["about"] = self._build_about_page(self.workspace)

    def _build_status_bar(self):
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        bar = tk.Frame(self, bg=TOPBAR_BG, height=34)
        bar.pack(fill="x")

        self.status_dot = tk.Label(bar, text="●", bg=TOPBAR_BG, fg=GREEN_OK, font=self.f_small)
        self.status_dot.pack(side="left", padx=(16, 6), pady=6)

        self.status_label = tk.Label(bar, text="Готов к работе", bg=TOPBAR_BG, fg=TEXT_MAIN, font=self.f_small)
        self.status_label.pack(side="left", pady=6)

        self.right_status_label = tk.Label(bar, text="Версия: 2.0.0", bg=TOPBAR_BG, fg=TEXT_MUTED, font=self.f_small)
        self.right_status_label.pack(side="right", padx=16, pady=6)

    def _show_page(self, page_key):
        for page in self._pages.values():
            page.pack_forget()
        self._pages[page_key].pack(fill="both", expand=True)
        self._current_page = page_key

        for key, btn in self._nav_buttons.items():
            if key == page_key:
                btn.configure(bg=SIDEBAR_ACTIVE, fg="#ffffff")
            else:
                btn.configure(bg=SIDEBAR_BG, fg="#dce9f7")

    def _build_home_page(self, parent):
        page = tk.Frame(parent, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1, padx=30, pady=26)

        left = tk.Frame(page, bg=CARD_BG)
        left.pack(side="left", fill="both", expand=True, padx=(0, 26))

        tk.Label(
            left,
            text="Добро пожаловать в WC-Co Analyzer!",
            bg=CARD_BG,
            fg=TEXT_MAIN,
            font=self.f_hero_title,
            wraplength=540,
            justify="left",
        ).pack(anchor="w")
        tk.Label(
            left,
            text="Автоматизированный анализ микроструктуры порошковых материалов",
            bg=CARD_BG,
            fg=TEXT_MUTED,
            font=self.f_hero_sub,
            wraplength=540,
            justify="left",
        ).pack(anchor="w", pady=(8, 24))

        self.run_btn = self._make_btn(
            left,
            "▶   Запустить расчёт",
            self._start_analysis,
            variant="primary",
            font=self.f_btn_lg,
            height=62,
            radius=16,
        )
        self.run_btn.pack(fill="x", pady=(0, 14))

        self._make_btn(
            left,
            "📁   Загрузить изображения",
            self._pick_input_folder,
            variant="secondary",
            font=self.f_btn_lg,
            height=58,
            radius=16,
        ).pack(fill="x")

        self.stop_btn = self._make_btn(
            left,
            "■   Остановить расчёт",
            self._stop_analysis,
            variant="danger",
            state="disabled",
            font=self.f_btn,
            height=46,
            padx=22,
            radius=13,
        )
        self.stop_btn.pack(anchor="w", pady=(14, 0))

        kpi_row = tk.Frame(left, bg=CARD_BG)
        kpi_row.pack(fill="x", pady=(26, 0))
        self._home_kpi_vars = {}

        init_count = self._count_input_images()
        init_density = f"{float(self._cfg.get('target_density', TARGET_BULK_DENSITY)):.2f} г/см³"
        cards_spec = [
            ("images", str(init_count), "Изображений"),
            ("particles", "0", "Частиц"),
            ("density", init_density, "Расчётная плотность"),
        ]
        for idx, (key, val, caption) in enumerate(cards_spec):
            box = tk.Frame(
                kpi_row,
                bg=SUBCARD_BG,
                highlightbackground=BORDER,
                highlightthickness=1,
                padx=16,
                pady=16,
            )
            box.pack(side="left", fill="x", expand=True, padx=(0 if idx == 0 else 12, 0))
            var = tk.StringVar(value=val)
            tk.Label(box, textvariable=var, bg=SUBCARD_BG, fg=TEXT_MAIN, font=self.f_kpi_val).pack()
            tk.Label(box, text=caption, bg=SUBCARD_BG, fg=TEXT_MUTED, font=self.f_small).pack(pady=(4, 0))
            self._home_kpi_vars[key] = var

        right = tk.Frame(page, bg=CARD_BG, width=540)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        img_frame = tk.Frame(right, bg=SUBCARD_BG, highlightbackground=BORDER, highlightthickness=1, padx=6, pady=6)
        img_frame.pack(fill="x")
        self.home_photo_label = tk.Label(img_frame, bg=SUBCARD_BG, cursor="hand2")
        self.home_photo_label.pack(fill="x")
        self.home_photo_label.bind("<Button-1>", lambda _e: self._open_full_preview())
        self._set_home_photo(self._current_preview_pil)

        tk.Label(
            right,
            text="Нажмите на изображение, чтобы открыть и приблизить",
            bg=CARD_BG,
            fg=TEXT_MUTED,
            font=self.f_small,
        ).pack(anchor="e", pady=(4, 0))

        feat_card = tk.Frame(
            right,
            bg=SUBCARD_BG,
            highlightbackground=BORDER,
            highlightthickness=1,
            padx=20,
            pady=18,
        )
        feat_card.pack(fill="x", pady=(14, 0))

        tk.Label(feat_card, text="Возможности программы:", bg=SUBCARD_BG, fg=TEXT_MAIN, font=self.f_section).pack(
            anchor="w", pady=(0, 10)
        )
        features = [
            "Автоматический анализ частиц",
            "Расчёт геометрических характеристик",
            "Гранулометрические распределения",
            "Экспорт результатов",
        ]
        for f_text in features:
            row = tk.Frame(feat_card, bg=SUBCARD_BG)
            row.pack(fill="x", pady=4)
            tk.Label(row, text="✔", bg=SUBCARD_BG, fg=GREEN_OK, font=self.f_ui_bold).pack(side="left", padx=(0, 10))
            tk.Label(row, text=f_text, bg=SUBCARD_BG, fg=TEXT_MAIN, font=self.f_ui).pack(side="left")

        return page

    def _build_results_page(self, parent):
        page = tk.Frame(parent, bg=BG)

        top_card = tk.Frame(page, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1, padx=20, pady=16)
        top_card.pack(fill="x", pady=(0, 12))

        title_row = tk.Frame(top_card, bg=CARD_BG)
        title_row.pack(fill="x", pady=(0, 14))
        tk.Label(title_row, text="◔  Результаты анализа", bg=CARD_BG, fg=TEXT_MAIN, font=self.f_section).pack(
            side="left"
        )

        act_row = tk.Frame(title_row, bg=CARD_BG)
        act_row.pack(side="right")

        self.report_btn = self._make_btn(
            act_row,
            "📊 Excel-отчёт",
            lambda: self._open_path(self._last_report),
            variant="primary",
            font=self.f_btn,
            height=40,
            padx=16,
            radius=11,
            state="disabled",
        )
        self.report_btn.pack(side="left", padx=(0, 8))

        self._make_btn(
            act_row,
            "⬇ Экспорт CSV",
            self._export_summary_csv,
            variant="secondary",
            font=self.f_btn,
            height=40,
            padx=16,
            radius=11,
        ).pack(side="left", padx=(0, 8))

        self._make_btn(
            act_row,
            "🔍 Открыть маску",
            self._open_selected_mask,
            variant="secondary",
            font=self.f_btn,
            height=40,
            padx=16,
            radius=11,
        ).pack(side="left", padx=(0, 8))

        self._make_btn(
            act_row,
            "🖼 Графики",
            lambda: self._open_path(os.path.join(self._cfg.get("output_folder", DEFAULT_OUTPUT_DIR), "plots")),
            variant="secondary",
            font=self.f_btn,
            height=40,
            padx=16,
            radius=11,
        ).pack(side="left")

        q_row = tk.Frame(top_card, bg=CARD_BG)
        q_row.pack(fill="x")
        self._q_vars = {}
        q_items = [
            ("d10", "D10", "—"),
            ("d50", "D50", "—"),
            ("d90", "D90", "—"),
            ("rho_calc", "Плотность (расч.)", "—"),
        ]
        for idx, (key, lbl, default_v) in enumerate(q_items):
            c = tk.Frame(
                q_row,
                bg=SUBCARD_BG,
                highlightbackground=BORDER,
                highlightthickness=1,
                padx=14,
                pady=12,
            )
            c.pack(side="left", fill="x", expand=True, padx=(0 if idx == 0 else 12, 0))
            tk.Label(c, text=lbl, bg=SUBCARD_BG, fg=TEXT_MUTED, font=self.f_small).pack()
            v = tk.StringVar(value=default_v)
            tk.Label(c, textvariable=v, bg=SUBCARD_BG, fg=TEXT_MAIN, font=self.f_kpi_val).pack(pady=(4, 0))
            self._q_vars[key] = v

        table_card = tk.Frame(page, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1, padx=18, pady=14)
        table_card.pack(fill="x", pady=(0, 12))

        t_top = tk.Frame(table_card, bg=CARD_BG)
        t_top.pack(fill="x", pady=(0, 8))
        tk.Label(
            t_top,
            text="▦  Таблица результатов (двойной клик по строке — открыть фото)",
            bg=CARD_BG,
            fg=TEXT_MAIN,
            font=self.f_ui_bold,
        ).pack(side="left")

        ttk.Label(t_top, text="Фильтр по фото:", style="Card.TLabel").pack(side="right", padx=(8, 6))
        self._search_var = tk.StringVar()
        self._search_var.trace_add("write", lambda *_: self._refresh_results_table())
        ttk.Entry(t_top, textvariable=self._search_var, width=22, font=self.f_ui).pack(side="right")

        tree_wrap = tk.Frame(table_card, bg=CARD_BG)
        tree_wrap.pack(fill="x")

        columns = ("photo", "d10", "d50", "d90", "span", "circ", "ar", "count", "q", "r2", "rho", "dev")
        headers = {
            "photo": "Фото",
            "d10": "D10",
            "d50": "D50",
            "d90": "D90",
            "span": "Span",
            "circ": "Круглость",
            "ar": "Отнош. сторон",
            "count": "Частиц",
            "q": "q",
            "r2": "R²",
            "rho": "ρ расч., г/см³",
            "dev": "Откл., %",
        }
        widths = {
            "photo": 150,
            "d10": 82,
            "d50": 82,
            "d90": 82,
            "span": 78,
            "circ": 98,
            "ar": 112,
            "count": 82,
            "q": 70,
            "r2": 70,
            "rho": 124,
            "dev": 94,
        }
        self.tree = ttk.Treeview(tree_wrap, columns=columns, show="tree headings", height=3)
        self.tree.column("#0", width=72, anchor="center", stretch=False)
        self.tree.heading("#0", text="Превью")

        for col in columns:
            self.tree.heading(col, text=headers[col], command=lambda c=col: self._sort_results(c))
            self.tree.column(col, width=widths[col], anchor="center", stretch=False)

        sy = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree.yview)
        sx = ttk.Scrollbar(tree_wrap, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sy.grid(row=0, column=1, sticky="ns")
        sx.grid(row=1, column=0, sticky="ew")
        tree_wrap.columnconfigure(0, weight=1)

        self.tree.bind("<<TreeviewSelect>>", self._on_result_selected)
        self.tree.bind("<Double-1>", self._open_selected_mask)
        self.tree.tag_configure("odd", background=ROW_ODD)

        charts_card = tk.Frame(page, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1, padx=18, pady=12)
        charts_card.pack(fill="both", expand=True)

        c_top = tk.Frame(charts_card, bg=CARD_BG)
        c_top.pack(fill="x", pady=(0, 6))
        tk.Label(c_top, text="📈  Графики анализа", bg=CARD_BG, fg=TEXT_MAIN, font=self.f_ui_bold).pack(side="left")
        self._chart_meta_label = ttk.Label(c_top, text="Ожидание расчёта", style="Muted.TLabel")
        self._chart_meta_label.pack(side="right")

        self._fig = Figure(figsize=(11.0, 2.7), dpi=96, facecolor=CARD_BG)
        self._axes = self._fig.subplots(1, 4)
        self._fig.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.18, wspace=0.28)
        self._canvas = FigureCanvasTkAgg(self._fig, master=charts_card)
        self._canvas.get_tk_widget().pack(fill="both", expand=True)
        self._render_demo_charts()

        return page

    def _build_theory_page(self, parent):
        page = tk.Frame(parent, bg=BG)

        header = tk.Frame(
            page, bg=CARD_BG, padx=26, pady=20, highlightbackground=BORDER, highlightthickness=1
        )
        header.pack(fill="x", pady=(0, 12))
        tk.Label(
            header, text="Теоретические основы анализа порошковых материалов", bg=CARD_BG, fg=TEXT_MAIN, font=self.f_hero_title
        ).pack(anchor="w")
        tk.Label(
            header,
            text=(
                "В разделе приведены понятия, методы и формулы, на которых основана "
                "обработка микроизображений в WC-Co Analyzer."
            ),
            bg=CARD_BG,
            fg=TEXT_MUTED,
            font=self.f_hero_sub,
            wraplength=1050,
            justify="left",
        ).pack(anchor="w", pady=(8, 0))

        shell = tk.Frame(page, bg=BG)
        shell.pack(fill="both", expand=True)
        canvas = tk.Canvas(shell, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(shell, orient="vertical", command=canvas.yview)
        content = tk.Frame(canvas, bg=BG)
        content_window = canvas.create_window((0, 0), window=content, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        def _sync_scroll_region(_event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _sync_content_width(event):
            canvas.itemconfigure(content_window, width=event.width)

        content.bind("<Configure>", _sync_scroll_region)
        canvas.bind("<Configure>", _sync_content_width)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def add_section(title, body_text, formula=None, note=None):
            card = tk.Frame(content, bg=CARD_BG, padx=22, pady=17, highlightbackground=BORDER, highlightthickness=1)
            card.pack(fill="x", pady=(0, 10))
            tk.Label(card, text=title, bg=CARD_BG, fg=TEXT_MAIN, font=self.f_section).pack(anchor="w")
            tk.Label(
                card,
                text=body_text,
                bg=CARD_BG,
                fg=TEXT_MAIN,
                font=self.f_ui,
                justify="left",
                anchor="w",
                wraplength=1040,
            ).pack(anchor="w", fill="x", pady=(8, 0))
            if formula:
                formula_box = tk.Frame(card, bg="#edf4fc", padx=12, pady=10)
                formula_box.pack(anchor="w", fill="x", pady=(10, 0))
                tk.Label(
                    formula_box,
                    text=formula,
                    bg="#edf4fc",
                    fg="#174a7e",
                    font=self.f_mono,
                    justify="left",
                    anchor="w",
                ).pack(anchor="w")
            if note:
                tk.Label(
                    card,
                    text=note,
                    bg=CARD_BG,
                    fg=TEXT_MUTED,
                    font=self.f_small,
                    justify="left",
                    anchor="w",
                    wraplength=1040,
                ).pack(anchor="w", pady=(8, 0))

        add_section(
            "1. Гранулометрический состав порошка",
            "Гранулометрический состав — распределение частиц порошкового материала по размерам.",
            "D10 = Q0.10;    D50 = Q0.50;    D90 = Q0.90\nSpan = (D90 − D10) / D50",
        )
        add_section(
            "2. Подготовка изображения и масштабная калибровка",
            "Перевод размеров из пикселей в микрометры выполняется с учётом физического размера пикселя.",
            "L(мкм) = L(px) · s\nA(мкм²) = A(px²) · s²",
        )
        add_section(
            "3. Сегментация частиц",
            "Основной режим — SAM; при отсутствии модели или весов используется резервный алгоритм OpenCV (порог Отсу).",
        )
        add_section(
            "4. Геометрические характеристики частиц",
            "Для каждой частицы рассчитываются эквивалентный диаметр, округлость и отношение сторон.",
            "dэкв = 2 · √(A / π)\nC = 4πA / P²\nAR = max(a, b) / min(a, b)",
        )
        add_section(
            "5. Метод хорд",
            "Подсчитываются непрерывные отрезки пикселей в строках и столбцах бинарной маски.",
            "lхорды = nпикс · s",
        )
        add_section(
            "6. Модель распределения Dinger–Funk",
            "Параметр q подбирается минимизацией квадратов отклонений между эмпирической и теоретической долями.",
            "P(D) = (D^q − Dmin^q) / (Dmax^q − Dmin^q)",
        )
        add_section(
            "7. Индекс упаковки и расчётная насыпная плотность",
            "Оценка плотности по двумерным метрикам и заданной теоретической плотности материала.",
            "Iупак,2D = ΣAчастиц / Aизображения\nKупак = 0,46 · √Cср / (1 + 0,05 · Span)\nρрасч = Kупак · ρтеор",
        )

        def _on_mousewheel(event):
            if self._current_page == "theory" and getattr(event, "delta", 0):
                canvas.yview_scroll(int(-event.delta / 120), "units")

        canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", _on_mousewheel))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))

        return page

    def _build_about_page(self, parent):
        page = tk.Frame(parent, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1, padx=32, pady=28)

        main_row = tk.Frame(page, bg=CARD_BG)
        main_row.pack(fill="both", expand=True)

        left = tk.Frame(main_row, bg=CARD_BG, width=250)
        left.pack(side="left", fill="y", padx=(0, 28))
        left.pack_propagate(False)

        logo = tk.Canvas(left, width=180, height=180, bg=CARD_BG, highlightthickness=0)
        logo.pack(pady=(28, 0))
        logo.create_oval(50, 16, 130, 96, outline=ACCENT, width=11)
        logo.create_oval(16, 76, 96, 156, outline=ACCENT, width=11)
        logo.create_oval(84, 76, 164, 156, outline=ACCENT, width=11)

        right = tk.Frame(main_row, bg=CARD_BG)
        right.pack(side="left", fill="both", expand=True)

        tk.Label(right, text="WC-Co Analyzer", bg=CARD_BG, fg=TEXT_MAIN, font=self.f_hero_title).pack(anchor="w")
        tk.Label(
            right,
            text="Система анализа микроструктуры порошковых материалов",
            bg=CARD_BG,
            fg=TEXT_MUTED,
            font=self.f_hero_sub,
        ).pack(anchor="w", pady=(6, 22))

        rows_data = [
            ("Версия:", "2.0.0"),
            ("Год выпуска:", "2026"),
            ("Для чего:", "Анализ микроструктуры и гранулометрических характеристик порошков WC–Co"),
            ("Разработана:", "Рокутова О.А., Забиров И.А., Веселова М.М. Руководители проекта: Фот Н.П., Туктамышева Л.М"),
        ]
        for label, val in rows_data:
            row = tk.Frame(right, bg=CARD_BG)
            row.pack(fill="x", pady=6)
            tk.Label(row, text=label, bg=CARD_BG, fg=TEXT_MUTED, font=self.f_ui_bold, width=18, anchor="w").pack(
                side="left"
            )
            tk.Label(
                row, text=val, bg=CARD_BG, fg=TEXT_MAIN, font=self.f_ui, anchor="w", wraplength=540, justify="left"
            ).pack(side="left", fill="x", expand=True)
            tk.Frame(right, bg=BORDER, height=1).pack(fill="x", pady=(8, 0))

        return page

    def _open_settings_dialog(self):
        win = tk.Toplevel(self)
        win.title("Параметры расчёта и журнал выполнения")
        win.geometry("880x700")
        win.configure(bg=BG)
        win.transient(self)

        vars_map = {}
        box = ttk.Labelframe(win, text=" Параметры расчёта и калибровки ", padding=(16, 12))
        box.pack(fill="x", padx=14, pady=(14, 10))
        box.columnconfigure(1, weight=1)

        path_rows = [
            ("Входная папка", "input_folder", "dir"),
            ("Папка результатов", "output_folder", "dir"),
            ("Чекпоинт SAM (.pth)", "checkpoint", "file"),
            ("Калибровка (CSV)", "calibration_file", "csv"),
        ]
        for r_idx, (lbl, key, kind) in enumerate(path_rows):
            ttk.Label(box, text=lbl, style="Card.TLabel").grid(row=r_idx, column=0, sticky="w", pady=6)
            v = tk.StringVar(value=self._cfg.get(key, ""))
            ttk.Entry(box, textvariable=v, font=self.f_ui).grid(row=r_idx, column=1, sticky="we", padx=(10, 10), pady=6)
            self._make_btn(
                box,
                "Обзор…",
                lambda k_type=kind, target_v=v: self._browse_into_var(k_type, target_v),
                variant="secondary",
                font=self.f_btn,
                height=36,
                padx=16,
                radius=10,
            ).grid(row=r_idx, column=2, sticky="e", pady=6)
            vars_map[key] = v

        num_line = ttk.Frame(box, style="Card.TFrame")
        num_line.grid(row=4, column=0, columnspan=3, sticky="we", pady=(8, 0))

        for i, (lbl, key, w) in enumerate([
            ("мкм/px:", "pixel_size", 8),
            ("ρ теор.:", "rho_theoretical", 8),
            ("ρ эталон:", "target_density", 8),
        ]):
            ttk.Label(num_line, text=lbl, style="Card.TLabel").grid(row=0, column=i * 2, sticky="w", padx=(0, 6))
            v = tk.StringVar(value=self._cfg.get(key, ""))
            ttk.Entry(num_line, textvariable=v, width=w, font=self.f_ui).grid(
                row=0, column=i * 2 + 1, sticky="w", padx=(0, 14)
            )
            vars_map[key] = v

        ttk.Label(num_line, text="SAM:", style="Card.TLabel").grid(row=0, column=6, sticky="w", padx=(0, 6))
        m_var = tk.StringVar(value=self._cfg.get("model_type", "vit_b"))
        ttk.Combobox(
            num_line, textvariable=m_var, values=("vit_b", "vit_l", "vit_h"), width=7, state="readonly", font=self.f_ui
        ).grid(row=0, column=7, sticky="w", padx=(0, 14))
        vars_map["model_type"] = m_var

        ttk.Label(num_line, text="Точек:", style="Card.TLabel").grid(row=0, column=8, sticky="w", padx=(0, 6))
        p_var = tk.StringVar(value=self._cfg.get("points_per_side", "32"))
        ttk.Spinbox(num_line, from_=8, to=64, increment=8, textvariable=p_var, width=6, font=self.f_ui).grid(
            row=0, column=9, sticky="w"
        )
        vars_map["points_per_side"] = p_var

        btn_line = tk.Frame(win, bg=BG)
        btn_line.pack(fill="x", padx=14, pady=(0, 10))

        def apply_and_save():
            try:
                new_cfg = self._validate_cfg({k: v.get().strip() for k, v in vars_map.items()})
            except ValueError as exc:
                messagebox.showerror("Проверьте параметры", str(exc), parent=win)
                return
            ensure_local_folders(new_cfg)
            self._cfg = new_cfg
            save_settings(new_cfg)
            self._refresh_home_image_count()
            self._append_log("Настройки сохранены в %s" % SETTINGS_FILE)
            win.destroy()

        def reset_defaults():
            d = default_settings()
            for k, v in vars_map.items():
                if k in d:
                    v.set(d[k])

        self._make_btn(
            btn_line, "✔ Сохранить", apply_and_save, variant="primary", font=self.f_btn, height=40, padx=18, radius=11
        ).pack(side="left", padx=(0, 8))
        self._make_btn(
            btn_line, "↺ Сброс", reset_defaults, variant="secondary", font=self.f_btn, height=40, padx=18, radius=11
        ).pack(side="left", padx=(0, 8))
        self._make_btn(
            btn_line,
            "📂 Папка результатов",
            lambda: self._open_path(vars_map["output_folder"].get().strip()),
            variant="secondary",
            font=self.f_btn,
            height=40,
            padx=18,
            radius=11,
        ).pack(side="left")

        log_box = ttk.Labelframe(win, text=" Журнал выполнения ", padding=(12, 10))
        log_box.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        txt = ScrolledText(
            log_box,
            wrap="word",
            font=self.f_mono,
            bg="#0e1e30",
            fg="#e6f0fa",
            relief="flat",
            padx=10,
            pady=8,
        )
        txt.pack(fill="both", expand=True)
        txt.insert("end", self.log_text_cache)
        txt.configure(state="disabled")

    def _browse_into_var(self, kind, var):
        initial = var.get().strip() or BASE_DIR
        if not os.path.exists(initial):
            initial = BASE_DIR
        elif os.path.isfile(initial):
            initial = os.path.dirname(initial)
        if kind == "dir":
            path = filedialog.askdirectory(initialdir=initial)
        elif kind == "csv":
            path = filedialog.askopenfilename(initialdir=initial, filetypes=[("CSV файлы", "*.csv"), ("Все файлы", "*.*")])
        else:
            path = filedialog.askopenfilename(
                initialdir=initial, filetypes=[("PyTorch чекпоинт", "*.pth *.pt"), ("Все файлы", "*.*")]
            )
        if path:
            var.set(os.path.normpath(path))

    def _count_input_images(self):
        path = self._cfg.get("input_folder", "")
        if not path or not os.path.isdir(path):
            return 0
        return len([f for f in os.listdir(path) if f.lower().endswith((".jpg", ".png", ".jpeg"))])

    def _refresh_home_image_count(self):
        if hasattr(self, "_home_kpi_vars") and not self._summary:
            self._home_kpi_vars["images"].set(str(self._count_input_images()))

    def _pick_input_folder(self):
        initial = self._cfg.get("input_folder", BASE_DIR)
        if not os.path.isdir(initial):
            initial = BASE_DIR
        path = filedialog.askdirectory(initialdir=initial)
        if path:
            self._cfg["input_folder"] = os.path.normpath(path)
            save_settings(self._cfg)
            self._refresh_home_image_count()
            self._append_log("Выбрана входная папка: %s" % self._cfg["input_folder"])

    def _open_path(self, path):
        if not path:
            return
        if not os.path.exists(path):
            messagebox.showinfo("Нет файла или папки", "Путь ещё не создан:\n%s" % path)
            return
        try:
            if os.name == "nt":
                os.startfile(path)
            else:
                opener = "open" if os.uname().sysname == "Darwin" else "xdg-open"
                subprocess.Popen([opener, path])
        except Exception as exc:
            messagebox.showerror("Ошибка", "Не удалось открыть:\n%s\n\n%s" % (path, exc))

    def _set_home_photo(self, pil_img):
        img = pil_img.copy()
        img.thumbnail((520, 330), _RESAMPLE)
        photo = ImageTk.PhotoImage(img)
        self.home_photo_label.configure(image=photo)
        self.home_photo_label.image = photo

    def _open_full_preview(self, pil_image=None, title=None):
        src_img = pil_image if pil_image is not None else self._current_preview_pil
        if src_img is None:
            return

        win = tk.Toplevel(self)
        win.title(title or self._current_preview_title or "Просмотр изображения")
        win.geometry("1120x820")
        win.minsize(720, 520)
        win.configure(bg="#0f172a")
        win.transient(self)

        toolbar = tk.Frame(win, bg="#1e293b", height=44)
        toolbar.pack(fill="x")

        zoom_lbl = tk.Label(toolbar, text="100%", bg="#1e293b", fg="#f8fafc", font=self.f_ui_bold, width=8)
        canvas = tk.Canvas(win, bg="#0f172a", highlightthickness=0, cursor="fleur")
        canvas.pack(fill="both", expand=True)

        orig_w, orig_h = src_img.size
        state = {
            "scale": 1.0,
            "offset_x": 0.0,
            "offset_y": 0.0,
            "photo": None,
            "img_id": None,
            "drag_x": 0,
            "drag_y": 0,
            "initialized": False,
        }

        def clamp_offsets():
            cw = max(canvas.winfo_width(), 1)
            ch = max(canvas.winfo_height(), 1)
            sw = orig_w * state["scale"]
            sh = orig_h * state["scale"]
            state["offset_x"] = (cw - sw) / 2.0 if sw <= cw else min(0.0, max(cw - sw, state["offset_x"]))
            state["offset_y"] = (ch - sh) / 2.0 if sh <= ch else min(0.0, max(ch - sh, state["offset_y"]))

        def render():
            clamp_offsets()
            new_w = max(1, int(round(orig_w * state["scale"])))
            new_h = max(1, int(round(orig_h * state["scale"])))
            photo = ImageTk.PhotoImage(src_img.resize((new_w, new_h), _RESAMPLE))
            state["photo"] = photo
            if state["img_id"] is None:
                state["img_id"] = canvas.create_image(state["offset_x"], state["offset_y"], anchor="nw", image=photo)
            else:
                canvas.itemconfigure(state["img_id"], image=photo)
                canvas.coords(state["img_id"], state["offset_x"], state["offset_y"])
            zoom_lbl.configure(text=f"{int(round(state['scale'] * 100))}%")

        def fit_to_window():
            cw = max(canvas.winfo_width(), 1)
            ch = max(canvas.winfo_height(), 1)
            state["scale"] = min(cw / orig_w, ch / orig_h, 1.0)
            state["offset_x"] = (cw - orig_w * state["scale"]) / 2.0
            state["offset_y"] = (ch - orig_h * state["scale"]) / 2.0
            render()

        def zoom_at(factor, cx=None, cy=None):
            cw = max(canvas.winfo_width(), 1)
            ch = max(canvas.winfo_height(), 1)
            cx = cw / 2.0 if cx is None else cx
            cy = ch / 2.0 if cy is None else cy
            old_scale = state["scale"]
            new_scale = min(max(old_scale * factor, 0.1), 12.0)
            if abs(new_scale - old_scale) < 1e-6:
                return
            img_x = (cx - state["offset_x"]) / old_scale
            img_y = (cy - state["offset_y"]) / old_scale
            state["scale"] = new_scale
            state["offset_x"] = cx - img_x * new_scale
            state["offset_y"] = cy - img_y * new_scale
            render()

        def set_100():
            cw = max(canvas.winfo_width(), 1)
            ch = max(canvas.winfo_height(), 1)
            state["scale"] = 1.0
            state["offset_x"] = (cw - orig_w) / 2.0
            state["offset_y"] = (ch - orig_h) / 2.0
            render()

        def on_wheel(event):
            if hasattr(event, "delta") and event.delta != 0:
                factor = 1.2 if event.delta > 0 else (1.0 / 1.2)
            elif getattr(event, "num", None) == 4:
                factor = 1.2
            elif getattr(event, "num", None) == 5:
                factor = 1.0 / 1.2
            else:
                return
            zoom_at(factor, event.x, event.y)

        def on_press(event):
            state["drag_x"], state["drag_y"] = event.x, event.y

        def on_drag(event):
            dx, dy = event.x - state["drag_x"], event.y - state["drag_y"]
            state["drag_x"], state["drag_y"] = event.x, event.y
            state["offset_x"] += dx
            state["offset_y"] += dy
            clamp_offsets()
            if state["img_id"] is not None:
                canvas.coords(state["img_id"], state["offset_x"], state["offset_y"])

        def on_configure(_event):
            if not state["initialized"] and canvas.winfo_width() > 20 and canvas.winfo_height() > 20:
                state["initialized"] = True
                fit_to_window()
            else:
                render()

        btn_style = dict(
            bg="#334155",
            fg="#f8fafc",
            activebackground="#475569",
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            font=self.f_ui_bold,
            padx=12,
            pady=4,
            cursor="hand2",
        )
        tk.Button(toolbar, text="−", command=lambda: zoom_at(1.0 / 1.25), **btn_style).pack(side="left", padx=(12, 4), pady=6)
        zoom_lbl.pack(side="left", padx=2)
        tk.Button(toolbar, text="+", command=lambda: zoom_at(1.25), **btn_style).pack(side="left", padx=4, pady=6)
        tk.Button(toolbar, text="100%", command=set_100, **btn_style).pack(side="left", padx=4, pady=6)
        tk.Button(toolbar, text="Вписать", command=fit_to_window, **btn_style).pack(side="left", padx=4, pady=6)

        canvas.bind("<MouseWheel>", on_wheel)
        canvas.bind("<Button-4>", on_wheel)
        canvas.bind("<Button-5>", on_wheel)
        canvas.bind("<ButtonPress-1>", on_press)
        canvas.bind("<B1-Motion>", on_drag)
        canvas.bind("<Double-Button-1>", lambda _e: fit_to_window())
        canvas.bind("<Configure>", on_configure)
        win.bind("<Escape>", lambda _e: win.destroy())

    def _set_preview(self, path, caption=""):
        try:
            with Image.open(path) as opened:
                img = opened.convert("RGB")
            self._current_preview_pil = img.copy()
            self._current_preview_title = caption or os.path.basename(path)
            self._set_home_photo(img)
        except Exception as exc:
            self._append_log("Предпросмотр недоступен: %s" % exc)

    def _open_selected_mask(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Выберите строку", "Сначала выберите строку в таблице результатов.")
            return
        photo = self.tree.item(sel[0], "values")[0]
        mask = os.path.join(self._cfg.get("output_folder", DEFAULT_OUTPUT_DIR), "masks", "mask_%s" % photo)
        if os.path.exists(mask):
            self._set_preview(mask, "mask_%s" % photo)
            self._open_full_preview(self._current_preview_pil, "mask_%s" % photo)
        else:
            messagebox.showinfo("Нет файла", "Маска ещё не создана:\n%s" % mask)

    def _export_summary_csv(self):
        if not self._summary:
            messagebox.showinfo("Нет данных", "Таблица результатов пока пуста.")
            return
        out_dir = self._cfg.get("output_folder", DEFAULT_OUTPUT_DIR)
        initial_dir = out_dir if os.path.isdir(out_dir) else BASE_DIR
        path = filedialog.asksaveasfilename(
            initialdir=initial_dir,
            initialfile="summary_results.csv",
            defaultextension=".csv",
            filetypes=[("CSV файлы", "*.csv"), ("Все файлы", "*.*")],
        )
        if not path:
            return
        try:
            fieldnames = [k for k in self._summary[0].keys() if k != "Mask_Path"]
            rows = [{k: r[k] for k in fieldnames} for r in self._summary]
            with open(path, "w", newline="", encoding="utf-8-sig") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            self._append_log("Сводная таблица сохранена в CSV: %s" % path)
            messagebox.showinfo("Готово", "Таблица экспортирована в:\n%s" % path)
        except Exception as exc:
            messagebox.showerror("Ошибка экспорта", str(exc))

    def _update_summary_cards(self, rows):
        if not rows:
            self._q_vars["d10"].set("—")
            self._q_vars["d50"].set("—")
            self._q_vars["d90"].set("—")
            self._q_vars["rho_calc"].set("—")
            self._home_kpi_vars["particles"].set("0")
            self._refresh_home_image_count()
            return

        avg_d10 = np.mean([float(r.get("D10", 0.0)) for r in rows])
        avg_d50 = np.mean([float(r.get("D50", 0.0)) for r in rows])
        avg_d90 = np.mean([float(r.get("D90", 0.0)) for r in rows])
        avg_rho = np.mean([float(r.get("Bulk_Density_g_cm3", 0.0)) for r in rows])
        total_particles = sum(int(r.get("Particles_Count", 0)) for r in rows)

        self._q_vars["d10"].set(f"{avg_d10:.1f} мкм")
        self._q_vars["d50"].set(f"{avg_d50:.1f} мкм")
        self._q_vars["d90"].set(f"{avg_d90:.1f} мкм")
        self._q_vars["rho_calc"].set(f"{avg_rho:.2f} г/см³")

        self._home_kpi_vars["images"].set(str(len(rows)))
        self._home_kpi_vars["particles"].set(f"{total_particles:,}".replace(",", " "))
        self._home_kpi_vars["density"].set(f"{avg_rho:.2f} г/см³")

    def _sort_results(self, col):
        if self._sort_col == col:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_col = col
            self._sort_desc = False
        self._refresh_results_table()

    def _refresh_results_table(self):
        query = self._search_var.get().strip().lower() if hasattr(self, "_search_var") else ""
        rows = [r for r in self._summary if not query or query in str(r.get("Photo", "")).lower()]

        key_map = {
            "photo": lambda r: str(r.get("Photo", "")).lower(),
            "d10": lambda r: float(r.get("D10", 0.0)),
            "d50": lambda r: float(r.get("D50", 0.0)),
            "d90": lambda r: float(r.get("D90", 0.0)),
            "span": lambda r: float(r.get("Span", 0.0)),
            "circ": lambda r: float(r.get("Mean_Circularity", 0.0)),
            "ar": lambda r: float(r.get("Mean_Aspect_Ratio", 0.0)),
            "count": lambda r: int(r.get("Particles_Count", 0)),
            "q": lambda r: float(r.get("q_optimal", 0.0)),
            "r2": lambda r: float(r.get("R2_Score", 0.0)),
            "rho": lambda r: float(r.get("Bulk_Density_g_cm3", 0.0)),
            "dev": lambda r: float(r.get("Deviation_from_Target_%", 0.0)),
        }
        if self._sort_col in key_map:
            rows = sorted(rows, key=key_map[self._sort_col], reverse=self._sort_desc)

        for item in self.tree.get_children():
            self.tree.delete(item)
        self._thumb_refs.clear()

        for idx, row in enumerate(rows):
            thumb_img = None
            mask_p = row.get("Mask_Path", "")
            if mask_p and os.path.isfile(mask_p):
                try:
                    with Image.open(mask_p) as opened:
                        im = opened.convert("RGB")
                    im.thumbnail((52, 34), _RESAMPLE)
                    thumb_img = ImageTk.PhotoImage(im)
                    self._thumb_refs.append(thumb_img)
                except Exception:
                    thumb_img = None

            self.tree.insert(
                "",
                "end",
                image=thumb_img if thumb_img is not None else "",
                values=(
                    row["Photo"],
                    row["D10"],
                    row["D50"],
                    row["D90"],
                    row["Span"],
                    row["Mean_Circularity"],
                    row["Mean_Aspect_Ratio"],
                    row["Particles_Count"],
                    row["q_optimal"],
                    row["R2_Score"],
                    row["Bulk_Density_g_cm3"],
                    row["Deviation_from_Target_%"],
                ),
                tags=("odd",) if idx % 2 else (),
            )

    def _on_result_selected(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        photo = self.tree.item(sel[0], "values")[0]
        payload = next((p for p in self._plot_payloads if p["photo"] == photo), None)
        if payload is not None:
            self._render_charts_for_payload(payload)

    def _render_demo_charts(self):
        ax0, ax1, ax2, ax3 = self._axes
        for ax in self._axes:
            ax.clear()
            ax.tick_params(labelsize=8.5)
            ax.grid(True, linestyle="--", alpha=0.35)

        x = np.linspace(2, 60, 120)
        kde_y = 0.032 * np.exp(-((x - 24.0) ** 2) / (2 * 11.0 ** 2))
        ax0.plot(x, kde_y, color="#2563eb", linewidth=1.6)
        ax0.fill_between(x, kde_y, color="#93c5fd", alpha=0.45)
        ax0.set_title("Распределение размеров", fontsize=9.5, fontweight="bold", color=TEXT_MAIN)
        ax0.set_xlabel("мкм", fontsize=8.5)

        p_th = (x ** 0.45 - 2 ** 0.45) / (60 ** 0.45 - 2 ** 0.45)
        p_ex = np.clip(p_th + 0.02 * np.sin(x * 0.25), 0, 1)
        ax1.plot(x, p_ex, color="#2563eb", linewidth=1.4, label="Эксперимент")
        ax1.plot(x, p_th, color="#ef4444", linestyle="--", linewidth=1.4, label="Модель")
        ax1.set_title("Dinger–Funk", fontsize=9.5, fontweight="bold", color=TEXT_MAIN)
        ax1.set_xlabel("мкм", fontsize=8.5)
        ax1.legend(fontsize=8, loc="lower right")

        ax2.bar(np.arange(12), [4, 9, 16, 25, 34, 30, 22, 15, 10, 6, 3, 1], color="#60a5fa", edgecolor="#2563eb", linewidth=0.6)
        ax2.set_title("Гистограмма диаметров", fontsize=9.5, fontweight="bold", color=TEXT_MAIN)
        ax2.set_xlabel("мкм", fontsize=8.5)

        ax3.bar(np.arange(12), [2, 6, 14, 24, 31, 27, 19, 13, 8, 5, 2, 1], color="#60a5fa", edgecolor="#2563eb", linewidth=0.6)
        ax3.set_title("Гистограмма истинных хорд", fontsize=9.5, fontweight="bold", color=TEXT_MAIN)
        ax3.set_xlabel("мкм", fontsize=8.5)

        self._chart_meta_label.configure(text="Ожидание расчёта")
        self._canvas.draw_idle()

    def _render_charts_for_payload(self, p):
        d, p_exp, p_theor, chords, photo = p["diameters"], p["p_exp"], p["p_theor"], p["chords"], p["photo"]
        ax0, ax1, ax2, ax3 = self._axes
        for ax in self._axes:
            ax.clear()
            ax.tick_params(labelsize=8.5)
            ax.grid(True, linestyle="--", alpha=0.35)

        if len(d) > 3:
            sns.kdeplot(x=d, fill=True, color="#2563eb", linewidth=1.5, ax=ax0)
        else:
            ax0.hist(d, bins=10, color="#60a5fa", alpha=0.8)
        ax0.set_title("Распределение размеров", fontsize=9.5, fontweight="bold", color=TEXT_MAIN)
        ax0.set_xlabel("мкм", fontsize=8.5)

        d_sorted = np.sort(d)
        ax1.scatter(d_sorted, p_exp, color="#2563eb", s=12, label="Эксперимент")
        ax1.plot(d_sorted, p_theor, color="#ef4444", linestyle="--", linewidth=1.4, label="Модель")
        ax1.set_title("Dinger–Funk", fontsize=9.5, fontweight="bold", color=TEXT_MAIN)
        ax1.set_xlabel("мкм", fontsize=8.5)
        ax1.legend(fontsize=8, loc="lower right")

        ax2.hist(d, bins=25, color="#60a5fa", edgecolor="#2563eb", linewidth=0.6)
        ax2.set_title("Гистограмма диаметров", fontsize=9.5, fontweight="bold", color=TEXT_MAIN)
        ax2.set_xlabel("мкм", fontsize=8.5)

        if len(chords) > 0:
            n_chords = len(chords)
            s_intervals = 3.322 * np.log10(n_chords) + 1
            xmin, xmax = chords.min(), chords.max()
            if xmax > xmin:
                h = (xmax - xmin) / s_intervals
                bins = np.arange(xmin, xmax + h, h)
                ax3.hist(chords, bins=bins, color="#60a5fa", edgecolor="#2563eb", linewidth=0.6)
            else:
                ax3.hist(chords, bins=10, color="#60a5fa", edgecolor="#2563eb", linewidth=0.6)
        ax3.set_title("Гистограмма истинных хорд", fontsize=9.5, fontweight="bold", color=TEXT_MAIN)
        ax3.set_xlabel("мкм", fontsize=8.5)

        self._chart_meta_label.configure(text=f"{photo}  •  D50={p['d50']:.2f} мкм  •  ρ={p['rho']:.2f} г/см³")
        self._canvas.draw_idle()

    def _append_log(self, text):
        self.log_text_cache += text + "\n"

    def _poll_queue(self):
        try:
            while True:
                msg = self._queue.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self._append_log(msg[1])
                elif kind == "progress":
                    self.status_label.configure(text=f"Выполняется: {msg[3]}")
                elif kind == "preview":
                    self._set_preview(msg[1], msg[2])
                elif kind == "done":
                    self._on_done(msg[1], msg[2], msg[3])
        except queue.Empty:
            pass
        self.after(120, self._poll_queue)

    def _validate_cfg(self, raw_cfg):
        cfg = default_settings()
        cfg.update(raw_cfg)
        for key, title in (
            ("pixel_size", "мкм/px"),
            ("rho_theoretical", "ρ теоретическая"),
            ("target_density", "ρ эталонная"),
        ):
            try:
                val = float(cfg[key])
            except ValueError:
                raise ValueError("Параметр «%s» должен быть числом." % title)
            if val <= 0:
                raise ValueError("Параметр «%s» должен быть больше нуля." % title)
        try:
            pps = int(cfg["points_per_side"])
            if pps < 2 or pps > 128:
                raise ValueError
        except ValueError:
            raise ValueError("«Точек на сторону» должно быть целым числом от 2 до 128.")
        return cfg

    def _start_analysis(self):
        try:
            cfg = self._validate_cfg(self._cfg)
        except ValueError as exc:
            messagebox.showerror("Проверьте параметры", str(exc))
            return

        ensure_local_folders(cfg)
        save_settings(cfg)
        self._cfg = cfg
        self._cancel.clear()
        self._summary = []
        self._plot_payloads = []
        self._last_report = ""
        self.log_text_cache = ""
        self._update_summary_cards([])
        self._refresh_results_table()
        self._render_demo_charts()
        self.report_btn.configure(state="disabled")

        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_dot.configure(fg=ACCENT)
        self.status_label.configure(text="Анализ выполняется…")

        self._worker = threading.Thread(target=self._worker_main, args=(cfg,), daemon=True)
        self._worker.start()

    def _stop_analysis(self):
        self._cancel.set()
        self.status_label.configure(text="Останавливаю…")

    def _worker_main(self, cfg):
        def log(text):
            self._queue.put(("log", text))

        def progress(value, maximum, status):
            self._queue.put(("progress", value, maximum, status))

        def preview(path, caption):
            self._queue.put(("preview", path, caption))

        try:
            summary, payloads = run_analysis(cfg, log, progress, self._cancel, preview)
            self._queue.put(("done", summary, payloads, None))
        except Exception as exc:
            log("ОШИБКА: %s" % exc)
            log(traceback.format_exc())
            self._queue.put(("done", [], [], str(exc)))

    def _on_done(self, summary, payloads, error):
        self.run_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_dot.configure(fg=GREEN_OK)

        if error:
            self.status_label.configure(text="Ошибка выполнения")
            messagebox.showerror("Ошибка анализа", error)
            return

        self._summary = summary or []
        self._plot_payloads = payloads or []
        self._update_summary_cards(self._summary)
        self._refresh_results_table()

        if self._plot_payloads:
            self._render_charts_for_payload(self._plot_payloads[0])

        self._last_report = os.path.join(self._cfg["output_folder"], "Geometry_Metrics_Report.xlsx")
        if os.path.isfile(self._last_report):
            self.report_btn.configure(state="normal")

        if self._summary:
            total_p = sum(int(r.get("Particles_Count", 0)) for r in self._summary)
            self.status_label.configure(text="Анализ завершён")
            self.right_status_label.configure(
                text=f"Обработано изображений: {len(self._summary)}  |  Найдено частиц: {total_p:,}".replace(",", " ")
            )
            self._show_page("results")
        else:
            self.status_label.configure(text="Готов к работе")
            messagebox.showinfo(
                "Нет результатов", "Не удалось получить данные ни по одному изображению. Подробности — в журнале."
            )

    def _on_close(self):
        if self._worker is not None and self._worker.is_alive():
            if not messagebox.askyesno("Выход", "Анализ ещё выполняется. Прервать и выйти?"):
                return
            self._cancel.set()
        try:
            save_settings(self._cfg)
        except Exception:
            pass
        self.destroy()


def main():
    app = ParticleApp()
    app.mainloop()


if __name__ == "__main__":
    try:
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    try:
        main()
    except Exception as exc:
        log_crash(exc)
        try:
            messagebox.showerror(
                "Критическая ошибка",
                f"Не удалось запустить приложение:\n{exc}\n\nПодробности записаны в:\n{CRASH_LOG_FILE}",
            )
        except Exception:
            pass
        sys.exit(1)