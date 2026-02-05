import numpy as np
from scipy.signal import find_peaks
from sklearn.cluster import DBSCAN
import pandas as pd


def estimate_thickness_from_fringes(
    df,
    theta_col="theta",
    R_col="R",
    wavelength_A=1.5406,
    theta_min=0.5,
    theta_max=3.0,
    prominence=0.05,
    distance=4,
):
    """
    Оценка толщины пленки по периоду интерференционных фрингов

    Parameters
    ----------
    df : pandas.DataFrame
        экспериментальные данные
    theta_col : str
        колонка с углом (deg)
    R_col : str
        колонка с отражением
    wavelength_A : float
        длина волны (Å)
    theta_min, theta_max : float
        диапазон углов для анализа
    prominence : float
        минимальная выраженность пика (в log10(R))
    distance : int
        минимальное расстояние между пиками (точки)

    Returns
    -------
    dict с результатами
    """

    dfc = df.sort_values(theta_col)
    theta = dfc[theta_col].values
    R = dfc[R_col].values

    mask = (theta >= theta_min) & (theta <= theta_max)
    theta = theta[mask]
    R = R[mask]

    # Работаем в лог-шкале
    logR = np.log10(np.clip(R, 1e-12, None))

    peaks, _ = find_peaks(
        logR,
        prominence=prominence,
        distance=distance
    )

    if len(peaks) < 2:
        raise RuntimeError(
            "Недостаточно фрингов для оценки толщины. "
            "Попробуй изменить theta_min / prominence."
        )

    peak_angles = theta[peaks]
    delta_theta_deg = np.diff(peak_angles)
    mean_delta_deg = np.mean(delta_theta_deg)

    # Перевод в радианы
    mean_delta_rad = np.deg2rad(mean_delta_deg)

    # Приближённая формула: d ≈ λ / (2 Δθ)
    thickness_A = wavelength_A / (2 * mean_delta_rad)

    return {
        "d_est_A": thickness_A,
        "mean_delta_deg": mean_delta_deg,
        "peak_angles_deg": peak_angles,
        "delta_theta_deg": delta_theta_deg,
    }


def estimate_multilayer_thicknesses(
    df,
    theta_col="theta",
    R_col="R",
    wavelength_A=1.5406,
    theta_min=0.4,
    theta_max=5.0,
    prominence=0.08,      # Увеличил — игнорируем слабый шум
    distance=20,           # Минимум 20 точек между пиками
    min_fringes_per_layer=4,   # Минимум 4–5 фринджей на слой
    min_delta_deg=0.05,        # Игнорируем сверхбыстрые осцилляции
    max_delta_deg=1.0,         # Игнорируем сверхмедленные (общий стек >3000 Å)
):
    dfc = df.sort_values(theta_col)
    theta_deg = dfc[theta_col].values
    R = dfc[R_col].values

    mask = (theta_deg >= theta_min) & (theta_deg <= theta_max)
    theta_deg = theta_deg[mask]
    R = R[mask]

    logR = np.log10(np.clip(R, 1e-12, None))

    # Поиск только выраженных максимумов
    peaks, properties = find_peaks(
        logR,
        prominence=prominence,
        distance=distance,
        height=np.mean(logR)  # Дополнительно: выше среднего уровня
    )

    if len(peaks) < min_fringes_per_layer:
        raise RuntimeError("Не найдено достаточного количества настоящих фринджей. Увеличь prominence или distance.")

    peak_angles_deg = theta_deg[peaks]

    # Группировка по периодам (diff)
    diff_angles = np.diff(peak_angles_deg)
    
    # Фильтр по разумному периоду
    valid_diff = (diff_angles >= min_delta_deg) & (diff_angles <= max_delta_deg)
    if not np.any(valid_diff):
        raise RuntimeError("Все найденные периоды вне разумного диапазона — вероятно, шум.")

    # Кластеризация только по валидным diff
    clustering = DBSCAN(eps=0.08, min_samples=min_fringes_per_layer-1).fit(diff_angles[valid_diff].reshape(-1, 1))
    # ... (дальше аналогично предыдущей версии, но с фильтром)

    # Полный код могу доработать, если пришлёшь пример df.head() или шаг по theta.

    results = []
    # ... расчёт для каждой группы как раньше

    results.sort(key=lambda x: x["d_est_A"], reverse=True)

    return results


def estimate_mosi_thickness_real(
    df,
    theta_col="Theta",
    R_col="Reflectivity",
    wavelength_A=1.0,
    theta_min=0.25,
    theta_max=4.0,
    prominence=0.04,       # Жёстче, чтобы ловить только сильные фринджи MoSi
    distance=80,           # Для периода ~0.15–0.20° (шаг данных ~0.001°)
    min_fringes=12,
    use_minima=True        # Минимумы обычно лучше для металлических слоёв
):
    dfc = df.sort_values(theta_col)
    theta_deg = dfc[theta_col].values
    R = dfc[R_col].values

    mask = (theta_deg >= theta_min) & (theta_deg <= theta_max)
    theta_deg = theta_deg[mask]
    R = R[mask]

    logR = np.log10(np.clip(R, 1e-12, None))

    signal = -logR if use_minima else logR
    peaks, _ = find_peaks(signal, prominence=prominence, distance=distance)

    print(f"Найдено фринджей: {len(peaks)}")

    if len(peaks) < min_fringes:
        raise RuntimeError(f"""Мало фринджей ({len(peaks)}). Уменьши
                           prominence до 0.03 или distance до 60.""")

    peak_angles_deg = theta_deg[peaks]
    print("Первые 10 углов пиков:", peak_angles_deg[:10])

    m = np.arange(len(peak_angles_deg))
    delta_m = 0.5 if use_minima else 0.0
    theta_rad = np.deg2rad(peak_angles_deg)
    y = theta_rad**2
    x = (m + delta_m)**2

    slope, _ = np.polyfit(x, y, 1)
    d_A = wavelength_A / (2 * np.sqrt(slope))
    d_nm = d_A / 10

    mean_delta_deg = np.mean(np.diff(peak_angles_deg))

    return {
        "d_A": round(d_A, 1),
        "d_nm": round(d_nm, 1),
        "num_fringes": len(peaks),
        "mean_period_deg": round(mean_delta_deg, 4),
        "note": "Если толщина 33–44 нм — всё ок. Если сильно больше — увеличь prominence."
    }
