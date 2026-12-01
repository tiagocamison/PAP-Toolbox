import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import chi2 as chi2_dist

from ._eiv import fit_eiv

from .latex import format_latex


def _fit_mask(x, x_range=None, fitranges=None):
    """Inclusive union of intervals; each observation is selected at most once."""
    if x_range is not None and fitranges is not None:
        raise ValueError("x_range und fitranges sind gegenseitig exklusiv.")
    if x_range is None and fitranges is None:
        return np.ones(len(x), dtype=bool)
    ranges = [x_range] if x_range is not None else fitranges
    try:
        ranges = list(ranges)
        if not ranges:
            raise ValueError("fitranges darf nicht leer sein.")
        mask = np.zeros(len(x), dtype=bool)
        for low, high in ranges:
            low, high = float(low), float(high)
            if not np.isfinite([low, high]).all() or low > high:
                raise ValueError("Fitbereiche benötigen endliche, aufsteigende Grenzen.")
            mask |= (x >= low) & (x <= high)
        return mask
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Fitbereiche benötigen endliche, aufsteigende Grenzen (minimum, maximum)."
        ) from exc


def _fit_errors(data, spec, n):
    if spec is None:
        return None
    if isinstance(spec, str):
        spec = data[spec]
    arr = np.asarray(spec, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.shape != (n,):
        raise ValueError("Fehler müssen skalar sein oder einen Eintrag pro Messpunkt haben.")
    return arr


def _at_bounds(params, bounds):
    """Numerical active-bound flag; not a confidence-region diagnostic."""
    lo, hi = (bounds.lb, bounds.ub) if hasattr(bounds, "lb") else bounds
    return bool(np.any(np.isclose(params, lo, rtol=1e-7, atol=1e-10) |
                       np.isclose(params, hi, rtol=1e-7, atol=1e-10)))


class FitResult:
    """
    Speichert die Ergebnisse eines Curve-Fits und stellt Hilfsfunktionen
    zum Plotten und Auswerten zur Verfügung.
    """

    def __init__(self, func, x_data, y_data, x_err, y_err, popt, pcov):
        self.func = func
        self.x_data = np.asarray(x_data, dtype=float)
        self.y_data = np.asarray(y_data, dtype=float)
        self.x_err = np.asarray(x_err, dtype=float) if x_err is not None else None
        self.y_err = np.asarray(y_err, dtype=float) if y_err is not None else None

        self.params = popt
        self.param_errs = np.sqrt(np.diag(pcov))
        self.cov_matrix = pcov
        self.effective_y_err = self.y_err
        self.fit_method = "vertical"
        self.x_adjusted = self.x_data.copy()
        self._orthogonal_pulls = None
        self.axes = None
        self.at_bounds = False

        if self.y_err is not None:
            residuals = self.y_data - self.func(self.x_data, *self.params)
            self.chi2 = np.sum((residuals / self.y_err) ** 2)
            self.ndof = len(self.x_data) - len(self.params)
            self.chi2_red = self.chi2 / self.ndof if self.ndof > 0 else np.nan
        else:
            self.chi2, self.ndof, self.chi2_red = np.nan, np.nan, np.nan

    @property
    def p_value(self):
        """Asymptotic chi-square goodness of fit; NaN when not applicable."""
        if self.at_bounds or not np.isfinite(self.chi2) or not np.isfinite(self.ndof) or self.ndof <= 0:
            return float("nan")
        return float(chi2_dist.sf(self.chi2, self.ndof))

    def evaluate(self, x):
        """Wertet die angefittete Funktion an den Stellen x aus."""
        return self.func(x, *self.params)

    @property
    def residuals(self):
        return self.y_data - self.evaluate(self.x_data)

    @property
    def pulls(self):
        """Signed normalized distances; for EIV, squared pulls sum to chi2."""
        if self._orthogonal_pulls is not None:
            return self._orthogonal_pulls.copy()
        if self.effective_y_err is None:
            raise ValueError("Pulls benötigen yerr oder xerr bei einem EIV-Fit.")
        return self.residuals / self.effective_y_err

    def plot_residuals(self, ax=None, *, standardized=False, xlabel="", ylabel=None):
        """Plot raw or standardized residuals of the selected measurements."""
        values = self.pulls if standardized else self.residuals
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 3))
        errors = np.ones_like(values) if standardized else self.effective_y_err
        ax.errorbar(self.x_data, values, xerr=self.x_err, yerr=errors,
                    fmt="x", color="black", capsize=3, label="Residuen")
        ax.axhline(0, linestyle="--", color="gray")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel or ("Pulls" if standardized else "Residuen"))
        ax.grid(True, linestyle="--", alpha=0.5)
        return ax

    def plot_with_residuals(self, *, title="", xlabel="", ylabel="",
                            standardized=False, plot_band=False, language="de",
                            **plot_kwargs):
        """Plot the fit and a shared-x residual panel."""
        if standardized:
            _ = self.pulls  # Fail before creating a figure if errors are missing.
        fig, (top, bottom) = plt.subplots(
            2, 1, sharex=True, figsize=(8, 7),
            gridspec_kw={"height_ratios": [3, 1]},
        )
        self.plot(ax=top, title=title, ylabel=ylabel, plot_band=plot_band,
                  language=language, **plot_kwargs)
        self.plot_residuals(ax=bottom, standardized=standardized, xlabel=xlabel)
        bottom.set_yscale('linear')
        top.set_xlabel("")
        fig.tight_layout()
        return top, bottom

    def print_results(self, param_names=None):
        """Gibt die gefitteten Parameter inkl. Fehler im PAP-Format aus."""
        print("=== FIT ERGEBNISSE ===")
        for i, (p_val, p_err) in enumerate(zip(self.params, self.param_errs)):
            name = param_names[i] if param_names and i < len(param_names) else f"p{i}"
            print(f"{name} = {format_latex(p_val, p_err)}")
        if not np.isnan(self.chi2_red):
            print(
                f"Fit-Güte: chi2 = {self.chi2:.2f}, ndof = {self.ndof} "
                f"-> chi2/ndof = {self.chi2_red:.2f}"
            )
        if np.isfinite(self.p_value):
            print(f"p (asymptotisch) = {self.p_value:.4g}")
        print("======================")

    def plot(
        self,
        ax=None,
        title="",
        xlabel="",
        ylabel="",
        data_label="Messdaten",
        fit_label="Fit",
        color_data="black",
        color_fit="red",
        plot_fit=True,
        plot_band=True,
        extra_points=100,
        x_lim=None,
        y_lim=None,
        language="de",
        residuals=False,
        standardized=False,
        xscale='linear',
        yscale='linear',
    ):
        """Plot the fit, optionally with a separate residual panel."""
        if residuals or standardized:
            if ax is not None:
                raise ValueError("Ein Residuenpanel benötigt eine neue Figure.")
            return self.plot_with_residuals(
                title=title, xlabel=xlabel, ylabel=ylabel, standardized=standardized,
                plot_band=plot_band, language=language, data_label=data_label,
                fit_label=fit_label, color_data=color_data, color_fit=color_fit,
                plot_fit=plot_fit, extra_points=extra_points, x_lim=x_lim, y_lim=y_lim,
                xscale=xscale, yscale=yscale,
            )
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        N = len(self.x_data)
        if N > 1000:
            fmt, alpha, markersize = ",", 0.5, 1
            err_every = max(1, N // 50)
            raster = True
        else:
            fmt, alpha, markersize = "x", 1.0, 5
            err_every = 1
            raster = False

        ax.errorbar(
            self.x_data,
            self.y_data,
            xerr=self.x_err,
            yerr=self.y_err,
            fmt=fmt,
            color=color_data,
            label=data_label,
            capsize=3 if N <= 1000 else 0,
            alpha=alpha,
            markersize=markersize,
            errorevery=err_every,
            rasterized=raster,
            zorder=5,
        )

        ax.set_xscale(xscale)
        ax.set_yscale(yscale)
        if x_lim is not None:
            ax.set_xlim(x_lim)
        if y_lim is not None:
            ax.set_ylim(y_lim)

        if plot_fit:
            current_xlim = ax.get_xlim()
            x_smooth = (np.geomspace(*current_xlim, extra_points) if xscale == 'log'
                        else np.linspace(*current_xlim, extra_points))
            y_smooth = self.evaluate(x_smooth)
            ax.plot(x_smooth, y_smooth, "-", color=color_fit, label=fit_label, zorder=4)

            if plot_band and self.cov_matrix is not None and not np.isinf(self.cov_matrix).all():
                try:
                    samples = np.random.multivariate_normal(self.params, self.cov_matrix, 1000)
                    y_samples = np.array([self.func(x_smooth, *p) for p in samples])
                    y_lower = np.percentile(y_samples, 15.87, axis=0)
                    y_upper = np.percentile(y_samples, 84.13, axis=0)
                    if language.casefold() == "de":
                        label = r"1$\sigma$ Fehlerband"
                    elif language.casefold() == "en":
                        label = r"1$\sigma$ Error Band"
                    else:
                        raise NotImplementedError("Sprache nicht supported: use 'de' or 'en'.")
                    ax.fill_between(
                        x_smooth,
                        y_lower,
                        y_upper,
                        color=color_fit,
                        alpha=0.2,
                        label=label,
                        zorder=3,
                    )
                except ValueError:
                    pass
            ax.set_xlim(current_xlim)

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.7)
        ax.legend()
        return ax


def fit_curve(func, df_or_dict, x_col, y_col, x_err_col=None, y_err_col=None,
              p0=None, *, x_range=None, fitranges=None, bounds=(-np.inf, np.inf),
              show=False, plot=None, report=None, residuals=False,
              standardized=False, **plot_kwargs):
    """Fit an arbitrary model with optional parameter bounds and fit intervals.

    x_range=(lo, hi) or fitranges=[(lo, hi), ...] selects an inclusive union.
    Error columns, scalar errors and full-length error arrays are supported.
    Positive x-errors activate orthogonal errors-in-variables regression.
    Zero x-errors fix the corresponding measured x. Without y-errors, y is
    treated as exact; this requires strictly positive x-errors and a regular
    local inverse. Otherwise the established curve_fit path is retained.
    bounds=(lower, upper) uses the same parameter order as func and p0.
    The model must act pointwise on a 1-D array of x values.
    """
    x_data = np.asarray(df_or_dict[x_col], dtype=float)
    y_data = np.asarray(df_or_dict[y_col], dtype=float)
    if x_data.ndim != 1 or y_data.shape != x_data.shape:
        raise ValueError("x und y müssen gleich lange eindimensionale Arrays sein.")
    x_err = _fit_errors(df_or_dict, x_err_col, len(x_data))
    y_err = _fit_errors(df_or_dict, y_err_col, len(x_data))
    mask = _fit_mask(x_data, x_range, fitranges)
    x_data, y_data = x_data[mask], y_data[mask]
    x_err = x_err[mask] if x_err is not None else None
    y_err = y_err[mask] if y_err is not None else None
    if not len(x_data) or not np.isfinite(x_data).all() or not np.isfinite(y_data).all():
        raise ValueError("Der Fitbereich benötigt endliche Messdaten.")
    if x_err is not None and (not np.isfinite(x_err).all() or np.any(x_err < 0)):
        raise ValueError("x-Fehler müssen endlich und nichtnegativ sein.")
    if y_err is not None and (not np.isfinite(y_err).all() or np.any(y_err <= 0)):
        raise ValueError("y-Fehler müssen endlich und strikt positiv sein.")

    if x_err is not None and np.any(x_err > 0):
        eiv = fit_eiv(func, x_data, y_data, x_err, y_err, p0, bounds)
        result = FitResult(func, x_data, y_data, x_err, y_err, eiv.params, eiv.cov)
        result.fit_method = "errors_in_variables"
        result.x_adjusted = eiv.x_adjusted
        result._orthogonal_pulls = eiv.pulls
        result.effective_y_err = eiv.effective_y_err
        result.chi2 = float(np.dot(eiv.pulls, eiv.pulls))
        result.ndof = len(x_data) - len(eiv.params)
        result.chi2_red = result.chi2 / result.ndof if result.ndof > 0 else np.nan
    else:
        kwargs = dict(p0=p0, bounds=bounds)
        if y_err is not None:
            kwargs.update(sigma=y_err, absolute_sigma=True)
        popt, pcov = curve_fit(func, x_data, y_data, **kwargs)
        result = FitResult(func, x_data, y_data, x_err, y_err, popt, pcov)

    result.at_bounds = _at_bounds(result.params, bounds)
    plot_requested = bool(show) if plot is None else bool(plot)
    report_requested = bool(show) if report is None else bool(report)
    if residuals or standardized:
        if plot is False:
            raise ValueError("Residuen benötigen einen Plot.")
        plot_requested = True
    if plot_requested:
        plot_kwargs.setdefault("xlabel", str(x_col))
        plot_kwargs.setdefault("ylabel", str(y_col))
        axes = result.plot(residuals=residuals, standardized=standardized, **plot_kwargs)
        result.axes = axes if isinstance(axes, tuple) else (axes,)
        plt.show()
    if report_requested:
        result.print_results()
    return result


def min_max_slope(x_data, y_data, y_err):
    """
    Berechnet die minimale und maximale Steigung für Handzeichnungen (PAP 1).
    Nimmt den ersten und letzten Messpunkt inklusive ihrer Fehlerbalken.
    """
    x = np.asarray(x_data, dtype=float)
    y = np.asarray(y_data, dtype=float)
    dy = np.asarray(y_err, dtype=float)

    idx = np.argsort(x)
    x, y, dy = x[idx], y[idx], dy[idx]

    m_max = ((y[-1] + dy[-1]) - (y[0] - dy[0])) / (x[-1] - x[0])
    m_min = ((y[-1] - dy[-1]) - (y[0] + dy[0])) / (x[-1] - x[0])

    m_opt = (y[-1] - y[0]) / (x[-1] - x[0])
    dm = abs(m_max - m_min) / 2.0

    print("=== MIN/MAX STEIGUNGEN FÜR MILLIMETERPAPIER ===")
    print(f"Optimale Steigung: m_opt = {m_opt:.4g}")
    print(f"Steilste Gerade:  m_max = {m_max:.4g}")
    print(f"Flachste Gerade:  m_min = {m_min:.4g}")
    print(f"Unsicherheit:     Delta m = {dm:.4g}")
    print("===============================================")

    return m_opt, dm
