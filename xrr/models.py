import numpy as np

# -----------------------------
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# -----------------------------

def kz_in_medium(theta_deg, wavelength_A, sld):
    """
    z-компонента волнового вектора в среде

    theta_deg : array
        угол падения (градусы)
    wavelength_A : float
        длина волны (Å)
    sld : float
        scattering length density (1e-6 Å^-2)

    return: complex ndarray (1/Å)
    """
    theta = np.deg2rad(theta_deg)
    k0 = 2 * np.pi / wavelength_A

    # перевод SLD в абсолютные единицы
    sld_abs = sld * 1e-6

    delta = (wavelength_A ** 2 / (2 * np.pi)) * sld_abs
    kx = k0 * np.sin(theta)

    kz = np.sqrt((k0 ** 2) * (1 - delta) - kx ** 2 + 0j)
    return kz


def fresnel_r(kz_i, kz_j, sigma=0.0):
    """
    Френелевский коэффициент отражения с учетом шероховатости (Nevot–Croce)

    sigma : Å
        RMS шероховатость интерфейса
    """
    r = (kz_i - kz_j) / (kz_i + kz_j)

    if sigma > 0:
        # Nevot–Croce roughness factor
        rough = np.exp(-2 * kz_i * kz_j * (sigma ** 2))
        r *= rough

    return r


# -----------------------------
# PARRATT (1 слой)
# -----------------------------

def parratt_single_layer(
    theta_deg,
    wavelength_A,
    d_film_A,
    sld_film,
    sld_substrate,
    sigma_air_film=0.0,
    sigma_film_sub=0.0,
):
    """
    Parratt reflectivity for:
    air / film / substrate

    Parameters
    ----------
    theta_deg : array
        угол падения (deg)
    wavelength_A : float
        длина волны (Å)
    d_film_A : float
        толщина пленки (Å)
    sld_film : float
        SLD пленки (1e-6 Å^-2)
    sld_substrate : float
        SLD подложки (1e-6 Å^-2)
    sigma_air_film : float
        шероховатость air/film (Å)
    sigma_film_sub : float
        шероховатость film/substrate (Å)

    Returns
    -------
    R : ndarray
        отражательная способность
    """

    # kz в каждом слое
    kz_air = kz_in_medium(theta_deg, wavelength_A, sld=0.0)
    kz_film = kz_in_medium(theta_deg, wavelength_A, sld=sld_film)
    kz_sub = kz_in_medium(theta_deg, wavelength_A, sld=sld_substrate)

    # коэффициенты отражения интерфейсов
    r01 = fresnel_r(kz_air, kz_film, sigma_air_film)
    r12 = fresnel_r(kz_film, kz_sub, sigma_film_sub)

    # фазовый множитель в пленке
    phase = np.exp(2j * kz_film * d_film_A)

    # Parratt recursion (2 интерфейса)
    r_total = (r01 + r12 * phase) / (1 + r01 * r12 * phase)

    R = np.abs(r_total) ** 2
    return R.real


# -----------------------------
# ОБЁРТКА ДЛЯ FIT
# -----------------------------

def model_single_layer(
    theta_deg,
    params,
    wavelength_A=1.5406,
):
    """
    Удобная обертка для фиттера

    params = {
        "d": float,
        "sld_film": float,
        "sld_sub": float,
        "sigma_af": float,
        "sigma_fs": float,
    }
    """

    return parratt_single_layer(
        theta_deg=theta_deg,
        wavelength_A=wavelength_A,
        d_film_A=params["d"],
        sld_film=params["sld_film"],
        sld_substrate=params["sld_sub"],
        sigma_air_film=params.get("sigma_af", 0.0),
        sigma_film_sub=params.get("sigma_fs", 0.0),
    )
