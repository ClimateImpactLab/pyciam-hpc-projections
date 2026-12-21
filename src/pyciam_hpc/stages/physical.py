"""The physical quantities behind pyCIAM's costs, for the case a segment chose.

pyCIAM returns dollars by case and cost type. What those dollars price it does not return:
they are computed here from the inputs it computes the costs from, with its formulas, so
that each quantity times its unit value is the cost of its type.

By region, trajectory, year, SSP and IAM:

    storm_deaths       expected deaths in storms, a year        stormPopulation / vsl
    storm_capital      capital destroyed by storms, dollars a year      stormCapital
    people_displaced   people who leave the land given up, a year: planned under a
                       retreat case, reactive without adaptation; none behind a dike
    capital_abandoned  capital that cannot move, left on that land, dollars a year
    land_lost          land given up to the sea, km2
    wetland_lost       wetland drowned, or all of it behind a dike, km2
    height             the height in metres the case is built or retreats to: of the
                       dike, of the retreat, or the sea level so far without adaptation

The first four are flows of the year; the areas and the height are levels.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from pyciam_hpc.config import QUANTITIES
from pyciam_hpc.stages import StepError

# the engines whose costs the quantities are checked against
PROJECTS = ("regional-scc",)

NAMES = QUANTITIES
# the quantities behind each cost type of storms
OF_STORMS = {"stormCapital": "storm_capital", "stormPopulation": "storm_deaths"}
# by impact region: what each quantity of its seg_ir becomes, with units. The people who
# leave are counted apart by how: the seg_ir of a region may have chosen differently.
BY_REGION = {
    "storm_deaths": {"storm_deaths": "people per year"},
    "storm_capital": {"storm_capital": "USD per year"},
    "people_displaced": {
        "people_displaced_planned": "people per year",
        "people_displaced_reactive": "people per year",
    },
    "capital_abandoned": {"capital_abandoned": "USD per year"},
    "land_lost": {"land_lost": "km2"},
    "wetland_lost": {"wetland_lost": "km2"},
    "height": {"protected_coast": "km", "retreated_coast": "km", "dike_height": "m"},
}
# what a region has for those to be shares of, with units
OF_REGION = {"coast_length": "km", "capital_exposed": "USD"}
UNITS = {
    "storm_deaths": "people per year",
    "storm_capital": "USD per year",
    "people_displaced": "people per year",
    "capital_abandoned": "USD per year",
    "land_lost": "km2",
    "wetland_lost": "km2",
    "height": "m",
}
STORM = ("stormCapital", "stormPopulation")
NO_ADAPTATION, PROTECT, RETREAT = "noAdaptation", "protect", "retreat"


def kind(case):
    """(noAdaptation, protect or retreat, the return period of its surge height)."""
    for name in (PROTECT, RETREAT):
        if case.startswith(name) and case[len(name) :].isdigit():
            return name, int(case[len(name) :])
    if case != NO_ADAPTATION:
        raise StepError(f"{case} is no case of pyCIAM's")
    return NO_ADAPTATION, None


class Exposure:
    """What one region's quantities are computed from: pyCIAM's inputs and surge lookup
    for it, as load_ciam_inputs gives them."""

    def __init__(self, inputs, surge):
        if inputs.sizes["seg"] != 1:
            raise StepError("the quantities are computed one region at a time")
        ds = inputs.isel(seg=0, drop=True)
        socio = ds.K.sum("elev").transpose("year", "ssp", "iam")

        def by_year(name):
            return ds[name].broadcast_like(socio).transpose(*socio.dims).values

        def by_bin(name):
            return ds[name].transpose("elev", *socio.dims).values

        self.years = ds.year.values
        if "elev_bounds" in ds:
            lower = ds.elev_bounds.sel(bound="lower").values.copy()
            self.width = ds.elev_bounds.sel(bound="upper").values - lower
        else:
            self.width = ds.elev.diff("elev").reindex(elev=ds.elev).bfill("elev").values
            lower = ds.elev.values - self.width / 2
        lower[0] = 0
        self.lower = lower
        # the adaptation period of each year, and the years each step and period span
        self.period = np.searchsorted(ds.at_start.values, self.years, side="right") - 1
        step = np.diff(self.years).astype(float)
        self.step = np.append(step, step[-1])
        self.span = np.bincount(self.period, weights=self.step)[self.period]
        self.area, self.marsh = ds.landarea.values, ds.wetland.values
        self.people, self.capital = by_bin("pop"), by_bin("K")
        self.everyone, self.everything = self.people.sum(axis=0), self.capital.sum(axis=0)
        # the share of a storm's losses that income does not avert
        self.exposed = 1 - by_year("rho")
        self.immobile = 1 - float(ds.mobcapfrac)
        self.surge_height = dict(
            zip(ds.return_period.values.tolist(), ds.surge_height.values.tolist(), strict=True)
        )
        self.accretion = float(ds.wmaxrate)
        if surge is None:
            raise StepError("the storm losses are read off a surge lookup, and there is none")
        table = surge.isel(seg=0, drop=True)
        self.lookup = {
            name: (
                table.lslr_by_seg.values,
                table.rh_diff_by_seg.values,
                table.frac_losses.sel(adapttype=name, costtype=list(STORM))
                .transpose("lslr", "rh_diff", "costtype")
                .values,
            )
            for name in (RETREAT, PROTECT)
        }

    def _below(self, height):
        """The share of each elevation bin below a height: (..., elev)."""
        return np.clip(height[..., None] - self.lower, 0, self.width) / self.width

    def heights(self, sea, refa, case):
        """The height of a case by (trajectory, year), and the one before it: of the year
        before without adaptation, of the adaptation period before otherwise."""
        name, years = kind(case)
        if name == NO_ADAPTATION:
            now = np.maximum.accumulate(np.maximum(sea, refa), axis=1)
        else:
            periods = range(self.period.max() + 1)
            plan = np.stack([sea[:, self.period == a].max(axis=1) for a in periods], axis=1)
            if years != 1:
                plan = plan + self.surge_height[years]
            now = np.maximum.accumulate(plan, axis=1)
        before = np.concatenate([np.zeros_like(now[:, :1]), now[:, :-1]], axis=1)
        if name == NO_ADAPTATION:
            return now, before
        return now[:, self.period], before[:, self.period]

    def _storms(self, name, sea, gap):
        """Expected yearly shares of capital destroyed and of people killed, read off the
        lookup as pyCIAM reads it: (trajectory, year, 2), zero outside the table."""
        levels, gaps, shares = self.lookup[name]
        if shares.sum() == 0:
            return np.zeros((*sea.shape, len(STORM)))
        read = RegularGridInterpolator(
            (levels, gaps), shares, bounds_error=False, fill_value=np.nan
        )
        return np.nan_to_num(read(np.stack([sea, gap], axis=-1)), nan=0.0)

    def _drowned(self, sea):
        """Wetland under the present sea level, less what keeps up with a slow rise."""
        wet = self._below(sea)
        rise = np.diff(sea, axis=1) / self.step[1:]
        rise = np.maximum(np.concatenate([rise[:, :1], rise], axis=1), 0)
        area = np.maximum(np.minimum(self.area * wet, self.marsh), self.marsh * wet)
        return area.sum(axis=-1) * np.minimum(1, (rise / self.accretion) ** 2)

    def of(self, sea, refa, case, drowned=None):
        """The quantities of one case: name -> (trajectory, year) or (trajectory, year,
        ssp, iam). sea is the local sea level in metres, (trajectory, year)."""
        name, years = kind(case)
        height, before = self.heights(sea, refa, case)
        nothing = np.zeros((*sea.shape, *self.everyone.shape[1:]))
        if name == PROTECT:
            out = {
                "people_displaced": nothing,
                "capital_abandoned": nothing,
                "land_lost": np.zeros(sea.shape),
                "wetland_lost": np.broadcast_to(self.marsh.sum(), sea.shape),
            }
        else:
            share = self._below(height)
            new = share - self._below(before)
            span = self.step if name == NO_ADAPTATION else self.span
            if name == RETREAT:
                new = np.maximum(new, 0)
            span = span[None, :, None, None]
            out = {
                "people_displaced": np.einsum("tye,eysi->tysi", new, self.people) / span,
                "capital_abandoned": self.immobile
                * np.einsum("tye,eysi->tysi", new, self.capital)
                / span,
                "land_lost": (share * self.area).sum(axis=-1),
                "wetland_lost": self._drowned(sea) if drowned is None else drowned,
            }
        if years == max(self.surge_height):
            # pyCIAM takes the highest protection and retreat as out of every storm's reach
            hit = np.zeros((*sea.shape, len(STORM)))
        else:
            lookup = PROTECT if name == PROTECT else RETREAT
            hit = self._storms(lookup, sea, np.maximum(height - sea, 0))
        out["storm_capital"] = hit[..., 0, None, None] * self.everything * self.exposed
        out["storm_deaths"] = hit[..., 1, None, None] * self.everyone * self.exposed
        out["height"] = height
        return out

    def chosen(self, sea, refa, best, cases):
        """The quantities of the case each trajectory, SSP and IAM chose: name ->
        (trajectory, year, ssp, iam) in float64. best holds positions in `cases`,
        (trajectory, ssp, iam)."""
        shape = (*sea.shape, *best.shape[1:])
        out = {name: np.zeros(shape) for name in NAMES}
        drowned = self._drowned(sea)
        for position in np.unique(best):
            mine = (best == position)[:, None]
            one = self.of(sea, refa, cases[position], drowned)
            for name in NAMES:
                value = one[name] if one[name].ndim == 4 else one[name][:, :, None, None]
                out[name] = np.where(mine, value, out[name])
        return out
