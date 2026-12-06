"""Life-cycle cost / present-worth arithmetic (end-of-year convention, discrete compounding).

Rates are dimensionless fractions per year (0.05 = 5 %); money uses the USD unit.
Matches the standard engineering-economics factors (P/F, P/A, geometric-gradient P/A1),
as used in NIST Handbook 135 style LCC studies.
"""

from __future__ import annotations

from ..units import Q_, q


def _r(x) -> float:
    return float(q(x).to("dimensionless").magnitude)


def pv_single(F, i, n):
    """(P/F, i, n): present value of a single amount F at end of year n."""
    return q(F) / (1 + _r(i)) ** n


def pv_uniform(A, i, n):
    """(P/A, i, n): present value of A at the end of each of years 1..n."""
    r = _r(i)
    if r == 0:
        return q(A) * n
    return q(A) * (1 - (1 + r) ** -n) / r


def pv_escalating(A1, i, e, n):
    """Present value of a series whose first payment A1 (end of year 1) grows at rate e per year."""
    r, g = _r(i), _r(e)
    if abs(r - g) < 1e-12:
        return q(A1) * n / (1 + r)
    return q(A1) * (1 - ((1 + g) / (1 + r)) ** n) / (r - g)


def lcc(capital, i, n, annual=(), one_time=(), salvage=Q_(0, "USD")):
    """Life-cycle cost.

    annual:   iterable of (name, first_year_amount, escalation_rate)
    one_time: iterable of (name, amount_in_todays_dollars, year, escalation_rate) e.g. replacements
    salvage:  residual value at year n (today's dollars, not escalated)
    Returns dict with each component's present value and the total.
    """
    out = {"capital": q(capital).to("USD")}
    for name, A1, e in annual:
        out[name] = pv_escalating(A1, i, e, n).to("USD")
    for name, amt, yr, e in one_time:
        out[name] = pv_single(q(amt) * (1 + _r(e)) ** yr, i, yr).to("USD")
    out["salvage"] = -pv_single(salvage, i, n).to("USD")
    out["total"] = sum(out.values(), Q_(0, "USD"))
    return out
