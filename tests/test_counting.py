import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.stats import chi2, poisson, norm

import pap_toolbox as pap


def constant(x, rate):
    return rate + np.zeros_like(x)


def test_constant_poisson_mle_with_zero_and_unequal_exposure():
    d = dict(x=np.arange(5.), n=[0,3,7,0,9], t=[1.,2.,3.,1.,4.])
    fit = pap.fit_poisson(constant,d,"x","n",exposure="t",p0=[1.],bounds=(0,np.inf))
    expected = sum(d["n"])/sum(d["t"])
    assert fit.params[0] == pytest.approx(expected,rel=1e-6)
    assert fit.cov_matrix[0,0] == pytest.approx(expected/sum(d["t"]),rel=2e-6)
    np.testing.assert_array_equal(fit.counts,d["n"])
    np.testing.assert_allclose(fit.expected_counts,expected*np.array(d["t"]),rtol=1e-6)
    assert fit.deviance == pytest.approx(np.sum(fit.pulls**2))
    assert np.isnan(fit.p_value)
    assert np.isnan(fit.chi2)
    assert fit.ndof == 4


def test_poisson_deviance_and_p_value():
    n=np.array([9,11,15,12,8,14])
    fit=pap.fit_poisson(constant,dict(x=np.arange(len(n)),n=n),"x","n",p0=[10],bounds=(0,np.inf))
    mu=np.mean(n)
    expected=2*np.sum(n*np.log(n/mu)-n+mu)
    assert fit.deviance==pytest.approx(expected,rel=1e-9)
    assert fit.p_value==pytest.approx(chi2.sf(expected,len(n)-1))
    assert fit.params[0]==pytest.approx(mu,rel=1e-6)


def test_poisson_zero_only_and_active_bound():
    fit=pap.fit_poisson(constant,dict(x=np.arange(4),n=np.zeros(4)),"x","n",p0=[1],bounds=(0,np.inf))
    assert 0<=fit.params[0]<1e-8
    assert fit.deviance<1e-7
    assert np.isnan(fit.p_value)
    fit=pap.fit_poisson(constant,dict(x=np.arange(4),n=[10]*4),"x","n",p0=[2],bounds=(0,5))
    assert fit.params[0]==pytest.approx(5)
    assert fit.at_bounds and np.isnan(fit.p_value)


def test_poisson_decay_against_known_likelihood_score():
    t=np.arange(8.)
    n=np.array([28,25,17,14,9,10,6,3])
    def decay(x,A,lam):
        return A*np.exp(-lam*x)
    fit=pap.fit_poisson(decay,dict(t=t,n=n),"t","n",p0=[25,.25],bounds=(0,np.inf))
    mu=fit.expected_counts
    assert np.sum(mu-n)==pytest.approx(0,abs=2e-5)
    assert np.dot(t,mu-n)==pytest.approx(0,abs=5e-5)
    J=np.column_stack((mu/fit.params[0],-t*mu))
    cov=np.linalg.inv((J/np.sqrt(mu)[:,None]).T@(J/np.sqrt(mu)[:,None]))
    np.testing.assert_allclose(fit.cov_matrix,cov,rtol=1e-6)


@pytest.mark.parametrize("bad", [[1,-1,2],[1,1.5,2],[1,np.nan,2]])
def test_poisson_rejects_noncounts(bad):
    with pytest.raises(ValueError,match="Zählwerte"):
        pap.fit_poisson(constant,dict(x=[0,1,2],n=bad),"x","n",p0=[1])


def test_poisson_selects_ranges_and_exposure(monkeypatch,capsys):
    monkeypatch.setattr(plt,"show",lambda:None)
    x=np.arange(1.,8.)
    t=np.arange(1.,8.)/2
    n=np.array([0,2,4,99,5,8,9])
    fit=pap.fit_poisson(constant,dict(x=x,n=n,t=t),"x","n",exposure="t",
                        p0=[2],bounds=(0,np.inf),fitranges=[(1,3),(5,7)],
                        show=True,residuals=True,yscale="log")
    keep=x!=4
    try:
        np.testing.assert_array_equal(fit.counts,n[keep])
        assert fit.params[0]==pytest.approx(sum(n[keep])/sum(t[keep]),rel=1e-6)
        assert len(fit.axes)==2
        assert fit.axes[0].get_yscale()=="log"
        assert fit.axes[1].get_yscale()=="linear"
        assert "Deviance" in capsys.readouterr().out
        assert fit.y_err.shape==(2,6)
    finally:
        plt.close(fit.axes[0].figure)


def test_background_covariance_shared_and_negative_net():
    n=np.array([4,1,10])
    t=np.array([2.,2.,5.])
    net,err,cov=pap.subtract_background(n,t,8,4,return_cov=True)
    np.testing.assert_allclose(net,n/t-2)
    np.testing.assert_allclose(cov,np.diag(n/t**2)+.5)
    np.testing.assert_allclose(err**2,np.diag(cov))
    assert net[1]<0
    rate,drate=pap.count_rate([0,4],2)
    np.testing.assert_array_equal(rate,[0,2])
    np.testing.assert_array_equal(drate,[0,1])


def test_garwood_zero_and_exact_tail():
    n=np.array([0,1,5,30])
    lo,hi=pap.poisson_interval(n,confidence=.95)
    assert lo[0]==0
    assert hi[0]==pytest.approx(-np.log(.025))
    np.testing.assert_allclose(poisson.sf(n[1:]-1,lo[1:]),.025)
    np.testing.assert_allclose(poisson.cdf(n,hi),.025)


def test_distribution_raw_aggregated_and_expected_normal_bins():
    counts=np.tile([0,1,2,2,3,4,5],40)
    raw=pap.compare_distributions(counts)
    k,w=np.unique(counts,return_counts=True)
    agg=pap.compare_distributions(k,w)
    assert raw.n==len(counts)
    assert raw.mean==pytest.approx(np.mean(counts))
    assert raw.variance==pytest.approx(np.var(counts,ddof=1))
    np.testing.assert_array_equal(raw.observed,agg.observed)
    for name in raw.fits:
        a,b=raw.fits[name],agg.fits[name]
        assert a.expected.sum()==pytest.approx(len(counts))
        np.testing.assert_allclose(a.expected,b.expected)
        assert a.chi2==pytest.approx(b.chi2)
        assert a.ndof>0
    normal=raw.fits["normal"]
    edges=np.r_[-np.inf,raw.support[:-1]+.5,np.inf]
    np.testing.assert_allclose(normal.expected,len(counts)*np.diff(norm.cdf(edges,np.mean(counts),np.std(counts))))


def test_distribution_degenerate():
    with pytest.warns(RuntimeWarning,match="Normalverteilung"):
        c=pap.compare_distributions([0,0,0])
    assert c.fits["poisson"].params["mu"]==0
    assert c.fits["poisson"].expected.sum()==pytest.approx(3)
    assert np.isnan(c.fits["normal"].p_value)


def test_integrate_exponential_and_broadcast():
    a=np.array([0.,1.,3.])
    b=a+.4
    v=pap.integrate_model(lambda t,A,lam:A*np.exp(-lam*t),a,b,4.,.6)
    np.testing.assert_allclose(v,4/.6*(np.exp(-.6*a)-np.exp(-.6*b)),rtol=1e-12)
    assert pap.integrate_model(lambda t:2.,1.,3.)==pytest.approx(4)


def test_gaussian_p_value_and_log_axes():
    x=np.arange(1.,7.)
    y=2*x+np.array([.1,-.2,.3,0,-.1,.2])
    for fit in (pap.fit_curve(lambda x,m:m*x,dict(x=x,y=y),"x","y",y_err_col=.3),
                pap.linear_fit(x,y,yerr=.3,fit_intercept=False)):
        assert fit.p_value==pytest.approx(chi2.sf(fit.chi2,fit.ndof))
        top,bottom=fit.plot(xscale="log",yscale="log",residuals=True,plot_band=False)
        try:
            assert top.get_xscale()==bottom.get_xscale()=="log"
            assert top.get_yscale()=="log" and bottom.get_yscale()=="linear"
            xx=top.lines[-1].get_xdata()
            np.testing.assert_allclose(xx[1:]/xx[:-1],xx[1]/xx[0])
        finally:
            plt.close(top.figure)


def test_invalid_counting_inputs():
    with pytest.raises(ValueError):
        pap.count_rate(3,0)
    with pytest.raises(ValueError):
        pap.subtract_background([1,2],1,[1,2],2)
    with pytest.raises(ValueError):
        pap.poisson_interval(1,confidence=1)
    with pytest.raises(ValueError):
        pap.integrate_model(lambda x:x,3,1)
    with pytest.raises(ValueError):
        pap.fit_poisson(constant,dict(x=[1,2],n=[1,2]),"x","n",p0=[0])
