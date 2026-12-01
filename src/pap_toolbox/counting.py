"""General helpers for independent Poisson counting experiments."""

from dataclasses import dataclass
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.special import xlogy
from scipy.stats import chi2, norm, poisson

from ._eiv import _initial_parameters, _parameter_derivatives, _covariance
from .fitting import FitResult, _fit_mask, _fit_errors, _at_bounds
from .latex import format_latex


def _counts(values):
    n = np.asarray(values, dtype=float)
    if not np.isfinite(n).all() or np.any(n < 0) or np.any(n != np.floor(n)):
        raise ValueError("Zählwerte müssen endliche, nichtnegative ganze Zahlen sein.")
    return n


def _time(values):
    t = np.asarray(values, dtype=float)
    if not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError("Messzeiten müssen endlich und strikt positiv sein.")
    return t


def count_rate(counts, time):
    """Rate N/t and plug-in standard error sqrt(N)/t (not an interval)."""
    n, t = np.broadcast_arrays(_counts(counts), _time(time))
    return n/t, np.sqrt(n)/t


def subtract_background(counts, time, background_counts, background_time, *,
                        return_cov=False):
    """Subtract one independently measured, shared background rate.

    Negative net rates are valid. With return_cov=True return (rate, error,
    covariance), with a flattened observation index for the covariance.
    """
    n, t = np.broadcast_arrays(_counts(counts), _time(time))
    nb, tb = _counts(background_counts), _time(background_time)
    if nb.ndim or tb.ndim:
        raise ValueError("Eine gemeinsame Untergrundmessung muss skalar sein.")
    net = n/t - nb/tb
    var = n/t**2 + nb/tb**2
    if return_cov:
        covariance = np.diag((n/t**2).ravel()) + float(nb/tb**2)
        return net, np.sqrt(var), covariance
    return net, np.sqrt(var)


def poisson_interval(counts, confidence=0.682689492137):
    """Central exact (Garwood) interval for a Poisson mean, not error widths."""
    n = _counts(counts)
    if not 0 < confidence < 1:
        raise ValueError("confidence muss zwischen 0 und 1 liegen.")
    alpha = 1-confidence
    lower = np.where(n == 0, 0., chi2.ppf(alpha/2, 2*n)/2)
    upper = chi2.isf(alpha/2, 2*(n+1))/2
    return lower, upper


def integrate_model(func, lower, upper, *params, order=32):
    """Integrate a vectorized model over intervals using Gauss-Legendre quadrature.

    Bounds broadcast; increase order for rapidly varying integrands.
    """
    a, b = np.broadcast_arrays(np.asarray(lower, float), np.asarray(upper, float))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(b < a):
        raise ValueError("Integrationsgrenzen müssen endlich und aufsteigend sein.")
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("order muss eine positive ganze Zahl sein.")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = (b-a)/2
    x = a[..., None] + half[..., None]*(nodes+1)
    values = np.broadcast_to(np.asarray(func(x, *params), float), x.shape)
    if not np.isfinite(values).all():
        raise ValueError("Modell ist im Integrationsintervall nicht endlich.")
    return half * np.sum(values*weights, axis=-1)


def _deviance_terms(n, mu):
    """Stable nonnegative Poisson deviance terms for n >= 0 and mu >= 0."""
    out = np.array(mu, dtype=float, copy=True)
    pos = n > 0
    a, b = n[pos], mu[pos]
    # Near equality, r-log1p(r) suffers cancellation; use its series.
    r = (b-a)/a
    near = np.abs(r) < 1e-3
    vals = np.empty_like(a)
    q = r[near]
    vals[near] = a[near]*q*q*(.5+q*(-1/3+q*(.25+q*(-.2+q/6))))
    with np.errstate(divide="ignore", invalid="ignore"):
        vals[~near] = (b[~near]-a[~near] +
                       xlogy(a[~near], a[~near])-xlogy(a[~near], b[~near]))
    out[pos] = vals
    return 2*np.maximum(out, 0.)


class PoissonFitResult(FitResult):
    """FitResult with Poisson deviance and observed/predicted counts.

    If exposure is supplied, evaluate(x) and the displayed data are rates;
    counts and expected_counts always contain the original counting units.
    """

    def __init__(self, func, x, n, exposure, params, covariance, bounds):
        self.counts = n.copy()
        self.exposure = exposure.copy()
        super().__init__(func, x, n/exposure, None, None, params, covariance)
        self.fit_method = "poisson"
        self.expected_counts = np.broadcast_to(self.evaluate(x), x.shape)*exposure
        terms = _deviance_terms(n, self.expected_counts)
        self._deviance_pulls = np.sign(n-self.expected_counts)*np.sqrt(terms)
        self.deviance = float(np.sum(terms))
        self.ndof = len(n)-len(params)
        self.deviance_red = self.deviance/self.ndof if self.ndof > 0 else np.nan
        self.at_bounds = _at_bounds(params, bounds)
        low, high = poisson_interval(n)
        self.y_err = np.vstack((n-low, high-n))/exposure
        self.effective_y_err = self.y_err

    @property
    def pulls(self):
        """Signed deviance residuals; squared sum equals the deviance."""
        return self._deviance_pulls.copy()

    @property
    def p_value(self):
        # Conservative rule of thumb, not an exact small-sample test.
        if self.ndof <= 0 or self.at_bounds or np.any(self.expected_counts < 5):
            return float("nan")
        if not np.isfinite(self.cov_matrix).all():
            return float("nan")
        return float(chi2.sf(self.deviance, self.ndof))

    def print_results(self, param_names=None):
        print("=== POISSON-FIT ===")
        for j, (value, error) in enumerate(zip(self.params, self.param_errs)):
            name = param_names[j] if param_names is not None and j < len(param_names) else f"p{j}"
            if np.isfinite(error):
                print(f"{name} = {format_latex(value, error)}")
            else:
                print(f"{name} = {value:.6g} (Unsicherheit nicht definiert)")
        print(f"Deviance = {self.deviance:.4g}, ndof = {self.ndof}, D/ndof = {self.deviance_red:.4g}")
        if np.isfinite(self.p_value):
            print(f"p (asymptotisch) = {self.p_value:.4g}")
        else:
            print("p (asymptotisch) nicht angegeben (kleine Erwartungswerte, Grenzen oder fehlende Kovarianz/ndof).")

    def plot(self, *args, plot_band=False, **kwargs):
        # The existing Gaussian parameter band is only a local approximation.
        return super().plot(*args, plot_band=plot_band and np.isfinite(self.cov_matrix).all(), **kwargs)


def fit_poisson(func, df_or_dict, x_col, y_col, p0=None, *, exposure=None,
                bounds=(-np.inf, np.inf), x_range=None, fitranges=None,
                show=False, plot=None, report=None, residuals=False,
                standardized=True, **plot_kwargs):
    """Fit independent raw counts by maximizing their Poisson likelihood.

    func(x,*params) predicts expected counts, or a rate if exposure (scalar,
    column or array of positive durations) is supplied. Fit ranges select
    the observed x. No Gaussian measurement weights or background-subtracted
    counts enter the likelihood. Models must predict finite nonnegative means.
    """
    x = np.asarray(df_or_dict[x_col], float)
    n = np.asarray(df_or_dict[y_col], float)
    if x.ndim != 1 or n.shape != x.shape:
        raise ValueError("x und Zählwerte müssen gleich lange eindimensionale Arrays sein.")
    t = np.ones_like(x) if exposure is None else _fit_errors(df_or_dict, exposure, len(x))
    mask = _fit_mask(x, x_range, fitranges)
    x, n, t = x[mask], _counts(n[mask]), _time(t[mask])
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Der Fitbereich benötigt endliche Messdaten.")
    start, lo, hi = _initial_parameters(func, p0, bounds)
    if len(n) < len(start):
        raise ValueError("Zu wenige Messpunkte für die Anzahl der Fitparameter.")

    def mean(params):
        return np.broadcast_to(np.asarray(func(x, *params), float), x.shape)*t

    initial = mean(start)
    if not np.isfinite(initial).all() or np.any(initial < 0) or np.any((initial == 0) & (n > 0)):
        raise ValueError("p0 muss endliche, zulässige Poisson-Erwartungswerte liefern.")

    def objective(params):
        mu = mean(params)
        # Extend only for invalid trial steps, penalizing negative means.
        # The accepted solution is checked against the exact physical domain.
        if not np.isfinite(mu).all():
            return np.full(2*len(n), 1e100)
        safe = np.maximum(mu, np.where(n > 0, np.finfo(float).tiny, 0.))
        pulls = np.sign(n-safe)*np.sqrt(_deviance_terms(n, safe))
        penalty = np.minimum(mu, 0.)/np.sqrt(np.maximum(n, 1.))
        return np.r_[pulls, penalty]

    opt = least_squares(objective, start, bounds=(lo, hi), x_scale="jac",
                        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=3000)
    mu = mean(opt.x)
    if not opt.success or not np.isfinite(mu).all() or np.any(mu < 0) or np.any((mu == 0) & (n > 0)):
        raise ValueError("Poisson-Fit nicht konvergiert oder unzulässige Erwartungswerte: "+opt.message)
    # Expected Fisher information, with absolute (not reduced-deviance-scaled)
    # covariance. At a degenerate mean or rank deficiency it is undefined.
    try:
        if np.any(mu <= 0):
            raise ValueError("Null-Erwartungswert")
        jac = _parameter_derivatives(func, x, opt.x, lo, hi)*t[:, None]
        covariance = _covariance(jac/np.sqrt(mu)[:, None])
    except (ValueError, np.linalg.LinAlgError):
        covariance = np.full((len(start),len(start)), np.nan)
        warnings.warn("Poisson-Parameterkovarianz nicht bestimmbar.", RuntimeWarning, stacklevel=2)
    fit = PoissonFitResult(func, x, n, t, opt.x, covariance, (lo, hi))
    plot_requested = bool(show) if plot is None else bool(plot)
    report_requested = bool(show) if report is None else bool(report)
    if residuals:
        if plot is False:
            raise ValueError("Residuen benötigen einen Plot.")
        plot_requested = True
    if plot_requested:
        plot_kwargs.setdefault("xlabel", str(x_col))
        plot_kwargs.setdefault("ylabel", str(y_col) if exposure is None else "Zählrate")
        axes = fit.plot(residuals=residuals, standardized=standardized if residuals else False,
                        **plot_kwargs)
        fit.axes = axes if isinstance(axes, tuple) else (axes,)
        plt.show()
    if report_requested:
        fit.print_results()
    return fit


@dataclass
class DistributionFit:
    params: dict
    param_errs: dict
    expected: np.ndarray
    chi2: float
    ndof: int
    p_value: float


@dataclass
class DistributionComparison:
    support: np.ndarray
    observed: np.ndarray
    mean: float
    variance: float
    n: int
    fits: dict
    ax: object = None

    def plot(self, ax=None):
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4))
        ax.bar(self.support, self.observed, alpha=.45, label="Messdaten")
        for name, fit in self.fits.items():
            ax.plot(self.support, fit.expected, "o-", label=name)
        ax.set_xlabel("Ereigniszahl (Randklassen inkl. Tails)")
        ax.set_ylabel("Häufigkeit")
        ax.legend()
        return ax

    def print_results(self):
        print(f"N = {self.n}, Mittelwert = {self.mean:.5g}, Varianz (Stichprobe) = {self.variance:.5g}")
        for name, fit in self.fits.items():
            print(f"{name}: {fit.params}, chi2 = {fit.chi2:.4g}, ndof = {fit.ndof}, p (näherungsweise) = {fit.p_value:.4g}")


def _grouped_chi2(observed, expected, nparams):
    """Merge adjacent bins until their expected count is at least five."""
    groups = []
    o = e = 0.
    for oi, ei in zip(observed, expected):
        o, e = o+oi, e+ei
        if e >= 5:
            groups.append([o,e])
            o = e = 0.
    if e or o:
        if groups:
            groups[-1][0] += o
            groups[-1][1] += e
        else:
            groups.append([o,e])
    dof = len(groups)-1-nparams
    if not groups or any(e < 5 for _, e in groups):
        return np.nan, dof, np.nan
    statistic = sum((o-e)**2/e for o,e in groups)
    return statistic, dof, float(chi2.sf(statistic,dof)) if dof > 0 else np.nan


def compare_distributions(counts, frequencies=None, *, distributions=("poisson", "normal"),
                          show=False):
    """Compare empirical integer count frequencies to Poisson and normal models.

    frequencies optionally supplies aggregated occurrence counts. Normal
    probabilities are integrated over integer bins (continuity correction).
    The outer bins include both tails. Parameters are fitted by sample moments;
    Pearson p-values after expected-count pooling are approximate diagnostics,
    not exact calibrated tests for parameters estimated before grouping.
    """
    x = _counts(counts)
    w = np.ones_like(x) if frequencies is None else _counts(frequencies)
    if x.ndim != 1 or w.shape != x.shape or np.sum(w) < 2:
        raise ValueError("Mindestens zwei Zählmessungen werden benötigt.")
    keep = w > 0
    x, w = x[keep], w[keep]
    size = int(np.sum(w))
    mean = float(np.dot(x,w)/size)
    var = float(np.dot(w,(x-mean)**2)/(size-1))
    std = float(np.sqrt(var*(size-1)/size))
    names = tuple(distributions)
    if not names or len(set(names)) != len(names) or any(v not in ("poisson","normal") for v in names):
        raise ValueError("distributions muss 'poisson' und/oder 'normal' enthalten.")
    lower = max(0, int(min(x.min(), mean-5*np.sqrt(mean), mean-5*std)))
    upper = int(np.ceil(max(x.max(), mean+5*np.sqrt(mean), mean+5*std)))
    if upper-lower > 100000:
        raise ValueError("Zu großer Histogrammbereich; Daten zuerst prüfen.")
    support = np.arange(lower, max(upper, lower+1)+1)
    observed = np.zeros(len(support))
    np.add.at(observed, x.astype(np.int64)-lower, w)
    edges = np.r_[-np.inf, support[:-1]+.5, np.inf]
    fits = {}
    for name in names:
        if name == "poisson":
            params, errors = {"mu":mean}, {"mu":np.sqrt(mean/size)}
            expected = size*np.diff(poisson.cdf(edges,mean))
        else:
            if std == 0:
                warnings.warn("Normalverteilung bei verschwindender Stichprobenvarianz nicht bestimmbar.",
                              RuntimeWarning, stacklevel=2)
                fits[name] = DistributionFit({"mu":mean,"sigma":0.},
                                             {"mu":np.nan,"sigma":np.nan},
                                             np.full(len(support),np.nan),np.nan,0,np.nan)
                continue
            params = {"mu":mean,"sigma":std}
            errors = {"mu":std/np.sqrt(size),"sigma":std/np.sqrt(2*size)}
            expected = size*np.diff(norm.cdf(edges,mean,std))
        stat,dof,p = _grouped_chi2(observed,expected,len(params))
        fits[name] = DistributionFit(params,errors,expected,stat,dof,p)
    result = DistributionComparison(support, observed, mean, var, size, fits)
    if show:
        result.ax = result.plot()
        result.print_results()
        plt.show()
    return result
