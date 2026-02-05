import numpy as np
from scipy.optimize import least_squares
from .models import model_single_layer


def residuals_logR(x, theta, logR_exp, wavelength_A, param_keys):
    params = dict(zip(param_keys, x))
    R_model = model_single_layer(theta, params, wavelength_A)

    # защита от log(0)
    R_model = np.clip(R_model, 1e-12, 1.0)

    return np.log10(R_model) - logR_exp


def fit_single_layer(
    df,
    theta_col="theta",
    R_col="R",
    wavelength_A=1.5406,
    initial_params=None,
    bounds=None,
):
    """
    Parratt fit: air / film / substrate

    Parameters
    ----------
    initial_params : dict
        {
            "d": Å,
            "sld_film": 1e-6 Å^-2,
            "sld_sub": 1e-6 Å^-2,
            "sigma_af": Å,
            "sigma_fs": Å
        }
    """

    if initial_params is None:
        initial_params = {
            "d": 400.0,
            "sld_film": 6.0,
            "sld_sub": 22.0,
            "sigma_af": 3.0,
            "sigma_fs": 3.0,
        }

    if bounds is None:
        bounds = {
            "d": (50, 5000),
            "sld_film": (0.1, 20),
            "sld_sub": (10, 40),
            "sigma_af": (0.0, 10.0),
            "sigma_fs": (0.0, 10.0),
        }

    dfc = df.sort_values(theta_col)
    theta = dfc[theta_col].values
    R_exp = dfc[R_col].values

    param_keys = list(initial_params.keys())
    x0 = np.array([initial_params[k] for k in param_keys])
    lb = np.array([bounds[k][0] for k in param_keys])
    ub = np.array([bounds[k][1] for k in param_keys])

    result = least_squares(
        residuals_logR,
        x0=x0,
        bounds=(lb, ub),
        args=(theta, R_exp, wavelength_A, param_keys),
        max_nfev=3000,
        xtol=1e-10,
        ftol=1e-10,
    )

    fitted_params = dict(zip(param_keys, result.x))
    R_fit = model_single_layer(theta, fitted_params, wavelength_A)

    return {
        "params": fitted_params,
        "R_fit": R_fit,
        "success": result.success,
        "cost": result.cost,
        "result": result,
    }
