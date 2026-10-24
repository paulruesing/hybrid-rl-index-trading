"""Script-local synthetic KO certificate set for the long-history benchmark (see ../PREREGISTRATION.md).

Differs from #63's `KOCertificateSet(underlying_price_series=..., base_price_inference_timestamps=...)`
in three pre-registered ways, without editing src/pipeline/financial_products.py:
1. Each generation is ISSUED at its inference timestamp (`issue_date`): no base price is
   extrapolated backwards over decades. With full-history products, a 2020 generation reaches back
   to 1995 'knocked out at the start' and gets rescued by `fix_initial_knockout`'s heuristics.
2. Knock-out is tested against the bar's adverse extreme (long: Low <= base, short: High >= base)
   when `barrier='lowhigh'`, or the close when `barrier='close'` (the sensitivity view). It is
   ABSORBING for both directions. (The library's `is_ko_series` makes the KO final only for longs,
   because it takes the persistence index from the long condition. Verified 2026-10-24: a short KO
   'un-knocks' when the price recovers, and its leverage resurrects to ~1e12.)
3. Financing = a constant base-price drift `financing_pa` per year (long base up, short base down).
   That's how real KO certificates charge financing; relative to equity it costs
   ~financing_pa x (L-1) per year. Primary 2.5%, sensitivity 0% / 2% (#63) / 4%.
Pricing is otherwise the library's (intrinsic value, risk_premium=0, subscription ratio 1).
"""
import numpy as np, pandas as pd
from src.pipeline.financial_products import KOCertificate, KOCertificateSet


class BarrierKOCertificate(KOCertificate):
    def __init__(self, *a, adverse_extreme: pd.Series = None, **kw):
        self._adverse = adverse_extreme
        super().__init__(*a, **kw)

    @property
    def is_ko_series(self):
        u = self.underlying_price_series
        ext = u if self._adverse is None else self._adverse.reindex(u.index).fillna(u)
        mask = (self.base_price_series >= ext) if self.direction == 'long' else (self.base_price_series <= ext)
        return pd.Series(np.maximum.accumulate(mask.to_numpy().astype(bool)), index=u.index, name='Knockout Bool')


def build_product_set(px: pd.Series, low: pd.Series, high: pd.Series, generation_timestamps,
                      financing_pa: float, barrier: str = 'lowhigh', leverages=(1.0, 2.0, 3.0, 4.0, 5.0)) -> KOCertificateSet:
    assert barrier in ('lowhigh', 'close')
    prods, n = [], 0
    for ts in generation_timestamps:
        ts = pd.Timestamp(ts)
        assert ts > px.index.min(), "issue date must be after series start (library getter returns None otherwise)"
        for direction in ('long', 'short'):
            for lev in leverages:
                n += 1
                adverse = None if barrier == 'close' else (low if direction == 'long' else high)
                k = BarrierKOCertificate(underlying_price_series=px, isin=f"SYN{direction[0].upper()}{n:05d}",
                                         direction=direction, issue_date=ts, scrape_data_if_possible=False,
                                         abs_base_price_change_per_annum=financing_pa, adverse_extreme=adverse)
                k.get_base_price_from_leverage(date=ts, leverage=lev, use_as_1st_base_price_tuple=True)
                prods.append(k)
    return KOCertificateSet(ko_certificates=prods)
