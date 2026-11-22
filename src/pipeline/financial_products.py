import os
import time
from datetime import datetime
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Literal, Union
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

import src.pipeline.web_interaction as webint

class KOCertificate:
    """
    KOCertificate Class

    The KOCertificate class models a future financial product's price evolution
    based on an underlying asset's time series. It uses base price changes,
    historical data, and additional parameters like risk premium and subscription
    ratio to estimate a financial product's pricing behavior.

    The class allows for product data to be automatically scraped using an ISIN
    identifier. It computes key attributes like intrinsic value, base price series,
    and a product's final value. Base prices can be inferred from calibration points
    or historical future prices. Directional strategies ("long" or "short") influence
    calculations, and multiple options are provided for overriding parameter values.

    Attributes
    ----------
    isin : str
        ISIN code used to identify a product for data scraping, if applicable.
    risk_premium : float
        A constant premium that adjusts intrinsic product value calculations.
    subscription_ratio : float
        A factor linking the changes in the underlying asset to the product's value.
    issue_date : str, optional
        The date from which the underlying price series is valid, filtering earlier data.
    date_base_price_tuple : (str, float)
        Tuple containing a date and corresponding base price for base price computations.
    date_base_price_tuple2 : (str, float), optional
        A second date and base price tuple used for interpolation purposes.
    base_price_change_per_annum : float, default 0.02
        A constant rate of base price increase used for base price approximation.
    direction : {"long", "short"}, optional
        The type of directional product strategy; inferred if not provided.
    scrape_data_if_possible : bool, default True
        Determines whether product data should be scraped using the provided ISIN.
    scrape_driver_executable_path : str, optional
        System path to the WebDriver executable needed for scraping product data.
    last_scrape_date : str, optional
        Date (ISO format) of this certificate's own most recent REAL (i.e. actually observed, not
        synthetically extrapolated) base-price scrape. Pure bookkeeping metadata -- not read by any
        pricing formula -- kept separate from `date_base_price_tuple`/`date_base_price_tuple2`, which
        may hold synthetic extrapolated points (SCRAPER_MIGRATION_AGENDA.md §5.2).
    last_scrape_base_price : float, optional
        Base price observed at `last_scrape_date`. See `last_scrape_date`.
    """
    def __init__(self,
                 underlying_price_series: pd.Series,
                 isin: str = None,
                 risk_premium: float = 0,
                 date_base_price_tuple: (str, float) = None,
                 date_base_price_tuple2: (str, float) = None,
                 abs_base_price_change_per_annum: float = 0.02,  # seems to be reasonable
                 historic_date_future_price_tuple: (str, float) = None,
                 subscription_ratio: float = 1,
                 issue_date: str = None,
                 direction: Literal['long', 'short'] = None,
                 scrape_data_if_possible: bool = True,
                 scrape_driver_executable_path: str = "",
                 last_scrape_date: str = None,
                 last_scrape_base_price: float = None,
                 ):
        """
        Class to process underlying price array and manage associated financial data for calculations like
        base price and intrinsic value series. This provides mechanisms to handle duplication in the
        price index, fetch external data if required, and infer additional key financial information based
        on provided or scraped data.

        Parameters
        ----------
        underlying_price_series : pd.Series
            A pandas Series of underlying prices with a datetime index or an equivalent structure
            convertible into a Series.
        isin : str, optional
            The International Securities Identification Number (ISIN) of the financial instrument. If
            provided, relevant data may be fetched through web scraping.
        risk_premium : float, optional
            A risk premium percentage to be applied. Defaults to 0.
        date_base_price_tuple : tuple of (str, float), optional
            Tuple containing the date (in string format) and corresponding base price.
        date_base_price_tuple2 : tuple of (str, float), optional
            Alternative tuple containing another date and corresponding base price.
        abs_base_price_change_per_annum : float, optional
            Absolute base price change per annum as a percentage. Defaults to 0.02 (2% presumed reasonable).
        historic_date_future_price_tuple : tuple of (str, float), optional
            Tuple containing a date and a future price to infer missing base price tuples.
        subscription_ratio : float, optional
            The subscription ratio, representing the number of underlying items each derivative
            represents. Defaults to 1.
        issue_date : str, optional
            The date of issue of the financial instrument.
        direction : {'long', 'short'}, optional
            Direction of the trade, either 'long' or 'short'.
        scrape_data_if_possible : bool, optional
            Flag indicating whether to scrape financial data from online sources if an ISIN is provided.
            Defaults to True.
        scrape_driver_executable_path : str, optional
            Path to the executable of a web driver for web scraping when needed.
        last_scrape_date : str, optional
            Date (ISO format) of this certificate's own most recent REAL base-price scrape. Pure
            bookkeeping metadata, not read by any pricing formula (SCRAPER_MIGRATION_AGENDA.md §5.2).
        last_scrape_base_price : float, optional
            Base price observed at `last_scrape_date`.
        """
        # convert underlying price array to pd.Series with DatetimeIndex:
        self._underlying_price_series = underlying_price_series if isinstance(underlying_price_series,
                                                                             pd.Series) else pd.Series(
            underlying_price_series.iloc[:, 0])
        self._underlying_price_series.index = pd.to_datetime(underlying_price_series.index)

        self._underlying_price_series = self._underlying_price_series[~self._underlying_price_series.index.duplicated(keep='first')]  # drop duplicate indices

        # if provided, overwrite all parameters through web scrape:
        if isin is not None and scrape_data_if_possible:
            risk_premium, subscription_ratio, current_base_price, issue_date = webint.fetch_future_info_from_boerse_fra(isin,
                                                                                                                 scrape_driver_executable_path)
            date_base_price_tuple = (datetime.today().strftime('%Y-%m-%d'), current_base_price)
        self.isin = isin

        self._issue_date = issue_date
        self.risk_premium = risk_premium
        self._direction = direction
        self.subscription_ratio = subscription_ratio
        self._base_price_change_per_annum = abs_base_price_change_per_annum

        # bookkeeping-only fields tracking this certificate's own most recent REAL observation
        # (SCRAPER_MIGRATION_AGENDA.md §5.2) -- kept separate from date_base_price_tuple/2, which
        # remain the (possibly-synthetic) interpolation anchors actually used for pricing. Not read
        # by any pricing formula.
        self.last_scrape_date = last_scrape_date
        self.last_scrape_base_price = last_scrape_base_price

        # initialise properties
        self._date_base_price_tuple = self._date_base_price_tuple2 = None
        # then access setters:
        self.date_base_price_tuple = date_base_price_tuple  # will be accessible through properties with setter for recalculation of base-price series
        self.date_base_price_tuple2 = date_base_price_tuple2  # set property to enforce datetime

        # infer missing base_price_tuple from historic_date_future_price_tuple (if provided)
        if historic_date_future_price_tuple is not None:
            if direction is None: raise AttributeError("direction must be provided for base price inference to prevent infinite recursion loop.")
            self.get_base_price_from_future_price(historic_date_future_price_tuple[0], historic_date_future_price_tuple[1],
                                                  use_as_1st_base_price_tuple=date_base_price_tuple is None and date_base_price_tuple2 is not None,
                                                  use_as_2nd_base_price_tuple=date_base_price_tuple2 is None and date_base_price_tuple is not None,)

        # private attributes for properties:
        self._is_ko_series = None
        self._base_price_series = self._intrinsic_value_series = None

    def get_base_price_from_future_price(self, date: str, future_price: float,
                                         use_as_1st_base_price_tuple=False, use_as_2nd_base_price_tuple=False):
        """
        Calculate the base price from the given future price and underlying price series.

        This function computes a base price based on the defined directional strategy ("long" or "short"), risk premium,
        subscription ratio, and the underlying price series for the specified date. Optionally, the computed base price can
        be used to update primary or secondary base price tuples for further processing.

        Parameters
        ----------
        date : str
            The date at which the future price is observed. If the hour information is missing, it is replaced with 10:00
            to ensure valid processing.
        future_price : float
            The future price that will be used to compute the base price.
        use_as_1st_base_price_tuple : bool, optional
            If True, updates the primary base price tuple with the computed base price and the given date. Default is False.
        use_as_2nd_base_price_tuple : bool, optional
            If True, updates the secondary base price tuple with the computed base price and the given date. Default is False.

        Returns
        -------
        float
            The calculated base price corresponding to the specified date and future price.
        """
        date = pd.Timestamp(date)
        if date.hour == 0: date = date.replace(hour=10)  # prevent errors if no hour was provided

        # computation:
        if self.direction == "long":
            base_price = (self.risk_premium - future_price) / self.subscription_ratio + self.underlying_price_series[date]
        else:  # for short
            base_price = (future_price - self.risk_premium) / self.subscription_ratio + self.underlying_price_series[date]

        # eventually rewrite base price tuples for recalculation of base price series:
        if use_as_1st_base_price_tuple: self.date_base_price_tuple = (date, base_price)
        if use_as_2nd_base_price_tuple: self.date_base_price_tuple2 = (date, base_price)

        return base_price

    def get_base_price_from_leverage(self, date: str, leverage: float,
                                         use_as_1st_base_price_tuple=False, use_as_2nd_base_price_tuple=False):
        """
        Calculates the base price from the provided leverage value and date.

        This method computes the base price of an asset based on the leverage ratio,
        subscription ratio, risk premium, and the underlying price series corresponding
        to a specific date. The computation formula adjusts depending on whether the
        position is 'long' or 'short'. Additionally, if specified, the computed base
        price and date combination can be stored as the first or second base price tuple
        for recalculations.

        Parameters
        ----------
        date : str
            Date for which the base price needs to be calculated. If the date contains
            no hour, it defaults to 10:00 AM.
        leverage : float
            The leverage ratio to be used for base price calculation.
        use_as_1st_base_price_tuple : bool, optional
            Indicates if the calculated base price and date should be stored as the
            first base price tuple. Default is False.
        use_as_2nd_base_price_tuple : bool, optional
            Indicates if the calculated base price and date should be stored as the
            second base price tuple. Default is False.

        Returns
        -------
        float
            The calculated base price of the asset for the given leverage and date.
        """
        date = pd.Timestamp(date)
        if date.hour == 0: date = date.replace(hour=10)  # prevent errors if no hour was provided

        # computation:
        if self.direction == "long":
            base_price = self.underlying_price_series[date] - (self.underlying_price_series[date] * self.subscription_ratio / leverage - self.risk_premium) / self.subscription_ratio
        else:  # for short
            base_price = self.underlying_price_series[date] + (self.underlying_price_series[date] * self.subscription_ratio / leverage - self.risk_premium) / self.subscription_ratio

        # eventually rewrite base price tuples for recalculation of base price series:
        if use_as_1st_base_price_tuple: self.date_base_price_tuple = (date, base_price)
        if use_as_2nd_base_price_tuple: self.date_base_price_tuple2 = (date, base_price)

        return base_price

    def plot(self, plot_size=(10, 10), leverage_lim=(0, 10)) -> None:
        """
        Plots the underlying price, base price, future price, and leverage series over time on two
        subplots. The first subplot shows price-related data while the second subplot illustrates the
        leverage series. The method allows for customizable plot size and leverage range limits.

        Parameters
        ----------
        plot_size : tuple of int, optional
            A tuple specifying the dimensions of the figure, given as (width, height). Default is (10, 10).
        leverage_lim : tuple of int, optional
            A tuple specifying the y-axis limits for the leverage plot, given as (lower_limit, upper_limit).
            Default is (0, 10).
        """
        fig, (ax, ax3) = plt.subplots(2, 1, figsize=plot_size)
        ax2 = ax.twinx()
        ax.plot(self.date_index, self.underlying_price_series, color='blue', label='Underlying Price')
        ax.plot(self.date_index, self.base_price_series, color='black', label='Base Price')
        if self.date_base_price_tuple is not None:
            ax.plot(self.date_base_price_tuple[0], self.date_base_price_tuple[1], 'ro', label='Base Price Anchor Point 1')
        if self.date_base_price_tuple2 is not None:
            ax.plot(self.date_base_price_tuple2[0], self.date_base_price_tuple2[1], 'mo', label='Base Price Anchor Point 2')
        ax2.plot(self.date_index, self.price_series, color='green', label='Future Price')
        ax.set_ylabel('Price [€]')
        ax2.set_ylabel('Price [€]')

        # plot leverage:
        ax3.plot(self.date_index, self.leverage_series, color='red', label='Leverage')
        ax.legend(loc='upper left')
        ax2.legend(loc='lower right')
        ax3.set_ylabel('Leverage [x]')
        ax3.set_xlabel('Date')
        ax3.set_ylim(leverage_lim)
        ax.grid(color='grey')
        ax2.grid(axis='y', color='lightgrey')
        ax3.grid()
        fig.tight_layout()

    def fix_initial_knockout(self, by: Literal['base_price', 'issue_date'] = 'base_price', abs_base_price_change_pa: float = None) -> None:
        """
        Fixes the initial knockout settings for a series based on specified criteria.

        Parameters
        ----------
        by : Literal['base_price', 'issue_date'], optional
            Determines the criterion to use for fixing the knockout settings.
            'base_price' sets the lowest price and corresponding date as the base price.
            'issue_date' sets the last knockout breach timestamp as the issue date.
            Default is 'base_price'.

        abs_base_price_change_pa : float, optional
            Absolute annualized base price change to enforce. If one of the base price tuples
            gets removed due to conflicts, the enforced annualized change will apply if provided.
        """
        if self.is_ko_series.iloc[0]:
            if by == 'base_price':
                lowest_date = self.date_index[np.argmin(self.underlying_price_series)]
                lowest_price = self.underlying_price_series.min()
                self.date_base_price_tuple2 = (lowest_date, lowest_price * (1.05 if self.direction == 'short' else 0.95))
            elif by == 'issue_date':
                last_ko_date = self.timestamp_last_ko_breach
                # if this leads to conflicting base_price definitions -> remove such inference points
                if self.date_base_price_tuple is not None:
                    if self.date_base_price_tuple[0] < last_ko_date:
                        self._date_base_price_tuple = None
                if self.date_base_price_tuple2 is not None:
                    if self.date_base_price_tuple2[0] < last_ko_date:
                        self._date_base_price_tuple2 = None

                self.issue_date = last_ko_date

                # if one of the tuples was removed and a base_price_change_pa to be set was provided
                if abs_base_price_change_pa is not None:
                    if self.date_base_price_tuple is None or self.date_base_price_tuple2 is None:
                        self.enforce_base_price_increase_per_annum(abs_increase_pa=abs_base_price_change_pa)

    # todo: simplify try/except structure, make coherent with base_price_series property and base_price_change_per_annum
    def enforce_base_price_increase_per_annum(self, abs_increase_pa: float = .02) -> None:
        """
        Enforces a base price increase of the underlying price series on a per annum basis.

        This method adjusts the base price of a financial instrument while taking into account
        its direction (long or short), the provided price increase rate, and the available data points.
        If no second inference point exists, it determines a new one by evaluating and manipulating
        the existing data point and inferring subsequent prices based on the time difference.

        Parameters
        ----------
        abs_increase_pa : float, optional
            The absolute rate of annual price increase (default is 0.02, i.e., 2% per annum).
            The sign is automatically adjusted based on the product's 'direction' (long or short).

        Returns
        -------
        None
        """
        # sign based on product's direction
        price_change_pa = np.abs(abs_increase_pa) * (-1 if self.direction == 'short' else 1)

        # keep the first inference point if
        #   only the first point is provided or
        #   is a short product and the first base price inference point is higher or long product and second inference point is higher
        # keep the second inference point if
        #   only the second point is provided
        #   or elsewise
        if self.date_base_price_tuple2 is None:
            use_first_point = True
        elif self.date_base_price_tuple is None:
            use_first_point = False
        elif (self.direction == 'short' and self.date_base_price_tuple[1] > self.date_base_price_tuple2[1]) or (
                self.direction == 'long' and self.date_base_price_tuple[1] < self.date_base_price_tuple2[1]):
            use_first_point = True
        else:
            use_first_point = False

        # derive respective points
        given_date = self.date_base_price_tuple[0] if use_first_point else self.date_base_price_tuple2[0]
        given_price = self.date_base_price_tuple[1] if use_first_point else self.date_base_price_tuple2[1]

        # derive new (second) date:
        try:  # set second date one year ahead:
            new_date = given_date + pd.Timedelta('364d')  # 364 equals exactly 52 weeks
            _ = self.underlying_price_series[new_date]
            is_one_month = False
            is_earlier = False  # whether new_date is before given_date

        except KeyError:  # if +1 Year is beyond provided data, set date back one year:
            try:
                new_date = given_date - pd.Timedelta('364d')
                _ = self.underlying_price_series[new_date]
                is_one_month = False
                is_earlier = True
            except KeyError:
                new_date = given_date - pd.Timedelta('28d')

                if new_date not in self.underlying_price_series.index:
                    # Find the closest index manually
                    index_array = self.underlying_price_series.index
                    pos = index_array.searchsorted(new_date, side="left")
                    if pos == 0:
                        new_date = index_array[0]  # Closest is the first item
                    elif pos == len(index_array):
                        new_date = index_array[-1]  # Closest is the last item
                    else:
                        # Determine whether the left or right neighbor is closer
                        before = index_array[pos - 1]
                        after = index_array[pos]
                        new_date = before if (new_date - before) <= (after - new_date) else after

                _ = self.underlying_price_series[new_date]
                is_one_month = True  # smaller timedelta (half year) leads to smaller base price change in below formula:
                is_earlier = True

        # change sign if new date is earlier (because then new price has to be higher for series to decrease)
        price_change_pa = price_change_pa * (-1 if is_earlier else 1)
        new_price = given_price * ((1 + price_change_pa) ** (1/12 if is_one_month else 1))

        # save as other inference point:
        if use_first_point:
            self.date_base_price_tuple2 = (new_date, new_price)
        else:
            self.date_base_price_tuple = (new_date, new_price)


    ### String representation ###
    def __str__(self) -> str:
        return self.describe()

    def __repr__(self) -> str:
        return self.describe()

    def describe(self) -> str:
        """
        describe(self) -> str

        Generate a detailed string representation of the `KOCertificate` instance, summarizing the
        price data attributes and product-specific details.

        The returned string includes the start and end dates of the price data, the product ISIN
        (if available), type, last base price, last leverage, absolute risk premium, subscription
        ratio, current price, and whether the knockout (KO) marker has been reached.

        Returns
        -------
        str
            A formatted string containing an overview of the `KOCertificate` instance, including
            relevant price data attributes and product-specific information.

        """
        intro_str = "------------------- KOCertificate Instance -------------------\n\n"
        data_str = f"Price Data Attributes:\n- start date: {self.date_index.min().strftime('%Y-%m-%d')}{' (equals issue date of product)' if self.issue_date is not None else ''}\n- end date: {self.date_index.max().strftime('%Y-%m-%d')}\n\n"
        product_str = f"Product Attributes:\n{f'- ISIN: {self.isin}\n- last base price: {self.base_price_series.iloc[-1]}\n' if self.isin is not None else ''}- type: {self.direction}\n- last leverage: {self.leverage_series.iloc[-1]}\n- risk premium (absolute): {self.risk_premium}\n- subscription ratio: {self.subscription_ratio}\n- current price: {self.price_series.iloc[-1]}\n- reached KO: {self.is_ko_series.iloc[-1]}\n\n"
        return intro_str + data_str + product_str

    ### Base price properties ###
    @property
    def date_base_price_tuple(self):
        """
        The primary base price calibration point.

        Returns
        -------
        tuple
            A tuple containing a date and corresponding base price.
        """
        return self._date_base_price_tuple

    @date_base_price_tuple.setter
    def date_base_price_tuple(self, value):
        """ Setting attribute triggers re-computation of base_price_series """
        if isinstance(value, tuple):
            if isinstance(value[0], str):
                date_str = value[0]
                if len(date_str) <= 10:
                    date_str += " 12:00:00"  # add time suffix if necessary
                    value = (date_str, value[1])
                value = (datetime.fromisoformat(date_str), value[1])   # convert to timestamp
        elif value is not None: raise ValueError("value must be a tuple or None")
        self._date_base_price_tuple = value
        self._base_price_series = None
        if self._date_base_price_tuple2 is not None:  # then p.a. recalculation is possible:
            self._base_price_change_per_annum = None

    @property
    def date_base_price_tuple2(self):
        """
        The secondary base price calibration point.

        Returns
        -------
        tuple
            A tuple containing a date and corresponding base price.
        """
        return self._date_base_price_tuple2

    @date_base_price_tuple2.setter
    def date_base_price_tuple2(self, value):
        """ Setting attribute triggers re-computation of base_price_series """
        if isinstance(value, tuple):
            if isinstance(value[0], str):
                date_str = value[0]
                if len(date_str) <= 10:
                    date_str += " 12:00:00"  # add time suffix if necessary
                    value = (date_str, value[1])
                value = (datetime.fromisoformat(date_str), value[1])   # convert to timestamp
        elif value is not None: raise ValueError("value must be a tuple or None")
        self._date_base_price_tuple2 = value
        self._base_price_series = None
        if self._date_base_price_tuple is not None:  # then p.a. recalculation is possible:
            self._base_price_change_per_annum = None

    @property
    def base_price_change_per_annum(self) -> float:
        """ Annual base price increase resulting from base price series. Typical values are between 0.02 and 0.05."""
        if self._base_price_change_per_annum is None:  # is set to none if base price series is overwritten
            if self.date_base_price_tuple is None or self.date_base_price_tuple2 is None:
                raise ValueError("Only one base_price_tuple provided. Please call enforce_base_price_increase_per_annum() or set both base_price_tuples before calling this property.")


            start = self.base_price_series[self.date_base_price_tuple[0]]

            try:  # look one year ahead:
                end = self.base_price_series[
                    self.date_base_price_tuple[0] + pd.Timedelta('364d')]  # 364 equals exactly 52 weeks
                is_one_month = False
                is_earlier = False  # whether end is before start

            except KeyError:  # if +1 Year is beyond provided data, look back one year:
                try:
                    end = self.base_price_series[self.date_base_price_tuple[0] - pd.Timedelta('364d')]
                    is_one_month = False
                    is_earlier = True
                except KeyError:  # if 1 year is too large look 1 month
                    end_date = self.date_base_price_tuple[0] - pd.Timedelta('28d')

                    # if end_date still not in base price index:
                    if end_date not in self.base_price_series.index:
                        # Find the closest index manually
                        index_array = self.base_price_series.index
                        pos = index_array.searchsorted(end_date, side="left")
                        if pos == 0:
                            end_date = index_array[0]  # Closest is the first item
                        elif pos == len(index_array):
                            end_date = index_array[-1]  # Closest is the last item
                        else:
                            # Determine whether the left or right neighbor is closer
                            before = index_array[pos - 1]
                            after = index_array[pos]
                            end_date = before if (end_date - before) <= (after - end_date) else after

                    end = self.base_price_series[end_date]

                    is_one_month = True
                    is_earlier = True

            # calculation:
            if end == start: return 0.0  # for leverage = 1 products this is relevant
            change_pa = (end / start).item() ** (12 if is_one_month else 1) - 1  # if difference is from one month, convert to annual rate
            change_pa *= -1 if is_earlier else 1  # correct sign if end was before start

            # save:
            self._base_price_change_per_annum = change_pa

        else:  # correct direction if attribute has already been provided
            self._base_price_change_per_annum = (np.abs(self._base_price_change_per_annum) * (-1 if self.direction == 'short' else 1)).item()

        return self._base_price_change_per_annum

    @base_price_change_per_annum.setter
    def base_price_change_per_annum(self, value):
        self._base_price_change_per_annum = value

    @property
    def base_price_series(self):
        """
        Time series of the interpolated base price used for pricing the future product.

        Returns
        -------
        pd.Series
            Interpolated base price series indexed by date.
        """
        if self._base_price_series is None:  # linear interpolation for base price calculation
            # amend date of base_price_tuple if too large for provided data:
            if pd.Timestamp(self.date_base_price_tuple[0]) > self.date_index.max():
                self.date_base_price_tuple = (self.date_index.max(), self.date_base_price_tuple[1])

            # get integer positions in date_index:
            if self._date_base_price_tuple2 is None:  # construct second price tuple from slope if not provided:
                # Bounds-check against the series' actual date range, not exact-timestamp bracket
                # indexing -- date0 +/- 364d/28d can legitimately land off the interpolated series'
                # native sampling grid (weekend/holiday/off-grid time) even though real coverage exists
                # nearby, and the old `series[date2]` KeyError check treated "off-grid" the same as
                # "out of range", cascading through all three fallbacks to an uncaught KeyError that
                # crashed the entire WorkflowProcess in production (2026-07-29, live).
                series_start, series_end = self.underlying_price_series.index.min(), self.underlying_price_series.index.max()
                date2 = self.date_base_price_tuple[0] + pd.Timedelta('364d')  # 364 equals exactly 52 weeks
                if date2 <= series_end:
                    is_one_month = False
                else:  # if +1 Year is beyond provided data, set date back one year:
                    date2 = self.date_base_price_tuple[0] - pd.Timedelta('364d')
                    if date2 >= series_start:
                        is_one_month = False
                    else:
                        date2 = self.date_base_price_tuple[0] - pd.Timedelta('28d')
                        is_one_month = True  # smaller timedelta (4 weeks) leads to smaller base price change in below formula:
                        # even 28d can exceed a very short underlying series' coverage -- clamp rather
                        # than ever raising:
                        if date2 < series_start:
                            date2 = series_start

                self._date_base_price_tuple2 = (date2, self.date_base_price_tuple[1] * ((1 + self.base_price_change_per_annum) ** (1/12 if is_one_month else 1)))

            # get_indexer(..., method='nearest'), not get_loc -- date0/date2 are arithmetic offsets
            # (+/-364d/28d) that need not land exactly on the underlying series' own sampling grid
            # (weekends/holidays/off-grid times); get_loc's exact-match requirement was the second half
            # of the 2026-07-29 production crash (the bounds-check above only fixed which offset is
            # chosen, not whether that offset is itself a real grid point). 'nearest' never raises.
            provided_dates = self.date_index.get_indexer(
                [self.date_base_price_tuple[0], self.date_base_price_tuple2[0]], method='nearest')
            provided_prices = [self.date_base_price_tuple[1], self.date_base_price_tuple2[1]]

            # do interpolation and safe series:
            self._base_price_series = pd.Series(index=self.date_index,
                                                # we use scipy interpolate because this extrapolates linear trends beyond provided data points:
                                                data=interp1d(provided_dates, provided_prices, kind='linear',
                                                              fill_value='extrapolate')(
                                                    # interp1d object has to be called with integer indices
                                                    range(0, len(self.date_index))),
                                                name='base_price_series'
                                                )

            # prevent base prices below zero:
            self._base_price_series[self._base_price_series < 0] = 0

        return self._base_price_series

    ### General properties ###
    @property
    def issue_date(self):
        return self._issue_date
    @issue_date.setter
    def issue_date(self, value):
        """ Setting issue date re-computes base price series. """
        self._issue_date = value
        self._base_price_series = None

    @property
    def timestamp_last_ko_breach(self):
        """ Get timestamp of final KO breach for eventual base price adjustment. """
        # recompute KO mask (because is_ko_series stays at True if once KO was breached)
        if self.direction == 'long': ko_mask = (self.base_price_series >= self.underlying_price_series)
        else: ko_mask = (self.base_price_series <= self.underlying_price_series)

        # check for first co breach counted from behind:
        reverse_iloc = np.argmax(ko_mask.iloc[::-1])
        if reverse_iloc == 0:  # returns 0 either,
            # if no breach is found:
            if not ko_mask.iloc[-1]:  # which is only the case if the last element is not True
                return None
            # or if breach lasts until end:
            else:
                reverse_iloc = np.argmin(ko_mask.iloc[::-1])

        # then also reverse the int index because it's based on the reversed series:
        iloc_last_breach = len(ko_mask) - 1 - reverse_iloc

        # return timestamp:
        return np.array(self.date_index)[iloc_last_breach]

    @property
    def is_ko_series(self):
        """ True if product breached KO price. """
        # check for KO breach:
        if self.direction == 'long': ko_mask = (self.base_price_series >= self.underlying_price_series)
        else: ko_mask = (self.base_price_series <= self.underlying_price_series)

        # KO is final from the first breach on. Uses the direction's own mask -- this used to take the LONG
        # condition for both directions, so a short knockout was not absorbing (#68); `.any()` instead of
        # `ko_index != 0` also keeps a breach on the very first step final.
        if ko_mask.any():
            ko_mask.iloc[int(np.argmax(ko_mask.values)):] = True

        return pd.Series(ko_mask, name='Knockout Bool')

    @property
    def direction(self) -> Literal['long', 'short']:
        """
        Indicates whether the product is currently 'long' or 'short' based on final values.

        Returns
        -------
        str
            'long' if underlying > base price, 'short' if underlying < base price.
        """
        if self._direction is None:
            try:
                if self.underlying_price_series.iloc[0] > self.base_price_series.iloc[0]: self._direction = 'long'
                else: self._direction = 'short'
            except TypeError:
                raise AttributeError("For direction inference base_price_series need to be given. Provide such, run inference from historic prices or leverages methods, or manually enter the direction.")
        return self._direction
    @direction.setter
    def direction(self, value: Literal['long', 'short']):
        self._direction = value

    @property
    def leverage_series(self) -> pd.Series:
        """
        Time series representing the leverage ratio of the product.

        Returns
        -------
        pd.Series
            Leverage values computed daily.
        """
        return pd.Series(index=self.date_index,
                         # numpy to accelerate computation:
                         data=(np.array(self.underlying_price_series) * self.subscription_ratio / np.array(
                             self.price_series)
                               * np.where(self.is_ko_series, 0, 1)  # multiply with 0 if KO is breached
                               ),
                         name='Leverage')

    @property
    def date_index(self):
        """
        Returns the index of the underlying time series.

        Returns
        -------
        pd.DatetimeIndex
            Dates associated with the underlying prices.
        """
        return self.underlying_price_series.index

    ### Price calculation ###
    @property
    def underlying_price_series(self):
        """ Underlying price series, considers issue_date attribute."""
        if self.issue_date is not None:
            if self._underlying_price_series.index.min() < pd.Timestamp(self.issue_date):
                return self._underlying_price_series[self.issue_date:]  # return prices starting at issue date
        else: return self._underlying_price_series  # return all provided prices
    @underlying_price_series.setter
    def underlying_price_series(self, value: pd.Series):
        """ Changing value re-computes base-price series. """
        self._underlying_price_series = value
        self._base_price_series = None

    @property
    def intrinsic_value_series(self):
        """
        Time series of the product's intrinsic value, which is
        (underlying - base price) * subscription ratio. Includes KO check.

        Returns
        -------
        pd.Series
            Intrinsic value per date.
        """
        intrinsic_value_array = np.abs(np.array(self.underlying_price_series) - np.array(
                             self.base_price_series)) * self.subscription_ratio

        # check for first knockout event:
        ko_index = np.argmax(self.is_ko_series)
        if ko_index != 0:
            intrinsic_value_array[ko_index:] = 10 ** -10  # after knockout initial value is zero (with small increment to prevent ZeroDivisionError
        else:  # returns 0 if no KO event is found
            # or if KO event is actually at index pos. 0:
            if self.is_ko_series.iloc[0]:
                print("[WARNING] With current provided base prices, KO is breached at first date of provided underlying price series. Either adjust issue_date (to postpone starting date) or base_price properties!")
                # find last KO breach by reversing mask and looking for first True:
                print(f"\tCurrent last KO breach is at {self.timestamp_last_ko_breach} with underlying price {self.underlying_price_series[self.timestamp_last_ko_breach]}!")
                intrinsic_value_array[ko_index:] = 10 ** -10

        return pd.Series(index=self.date_index,
                         # numpy to accelerate computation:
                         data=intrinsic_value_array,
                         name='Intrinsic Value')

    @property
    def price_series(self):
        """
        Resulting price series of the future product, incorporating
        intrinsic value and constant risk premium.

        Returns
        -------
        pd.Series
            Final product prices over time.
        """
        price_array = np.array(self.intrinsic_value_series) + self.risk_premium

        # return as Series:
        return pd.Series(index=self.date_index,
                  data=price_array,
                  name='Future Price')

    def update_product_details_from_scrape(self, scrape_driver_executable_path: str = "",
                                           use_as_2nd_base_price: bool = True,
                                           update_issue_date: bool = False):
        """
        Updates product details by fetching updated information from an external source using a scraping
        driver. Specifically, it retrieves the risk premium, subscription ratio, current base price, and
        issue date for the product, and updates relevant attributes accordingly. Optionally, the current
        base price can be stored in an alternative attribute for further usage.

        Parameters
        ----------
        scrape_driver_executable_path : str, optional
            Path to the executable file for the web scraping driver, if required for fetching the future
            information. Defaults to an empty string.
        use_as_2nd_base_price : bool, optional
            Flag to determine whether to use the fetched base price to update the secondary base price
            tuple (`date_base_price_tuple2`), as opposed to the primary one (`date_base_price_tuple`).
            Defaults to True.

        """
        self.risk_premium, self.subscription_ratio, current_base_price, issue_date = webint.fetch_future_info_from_boerse_fra(self.isin,
                                                                                                             scrape_driver_executable_path)

        # sometimes the issue date is very shortly, to prevent calculation errors in irrelevant timespans
        if update_issue_date: self.issue_date = issue_date

        if use_as_2nd_base_price:
            self.date_base_price_tuple2 = (datetime.today().strftime('%Y-%m-%d'), current_base_price)
        else:
            self.date_base_price_tuple = (datetime.today().strftime('%Y-%m-%d'), current_base_price)


@dataclass
class ScrapeReport:
    """
    Summary of one `KOCertificateSet.from_onvista_scrape` run (SCRAPER_MIGRATION_AGENDA.md §7.1).

    Attributes
    ----------
    n_total_candidates : int
        Rows returned by onvista (both directions) this run.
    n_success : int
        Certificates updated via algebraic derivation or a successful Stammdaten fallback -- no
        carry-forward needed.
    n_partial : int
        Certificates updated, but via carried-forward `subscription_ratio`/`risk_premium` or
        `base_price` from the previous cycle (SCRAPER_MIGRATION_AGENDA.md §4.3 step 5).
    n_carried_forward_missing : int
        Previously-known certificates absent from this run's onvista table, carried forward
        unchanged.
    n_failed : int
        Brand-new certificates dropped this cycle because both the algebraic derivation and the
        Stammdaten fallback failed (§4.3 step 6).
    failed_isins : list[str]
        ISINs dropped this cycle (see `n_failed`).
    stammdaten_fallback_isins : list[str]
        ISINs for which a Stammdaten fetch was attempted this run (algebraic derivation implausible).
    tolerance_warnings : list[str]
        Human-readable warnings logged when an algebraic-vs-Stammdaten cross-check (§4.4) exceeded
        the configured tolerance.
    stammdaten_skipped_deadline_isins : list[str]
        ISINs whose Stammdaten fetch was skipped because `from_onvista_scrape`'s
        `stammdaten_deadline` had passed (FINDINGS_LEDGER.md #75); they fell through to carry-forward.
    """
    n_total_candidates: int
    n_success: int
    n_partial: int
    n_carried_forward_missing: int
    n_failed: int
    failed_isins: list = field(default_factory=list)
    stammdaten_fallback_isins: list = field(default_factory=list)
    tolerance_warnings: list = field(default_factory=list)
    stammdaten_skipped_deadline_isins: list = field(default_factory=list)


def _finite_or_none(value) -> Union[float, None]:
    """ Normalises NaN/None/non-numeric to None, otherwise returns a plain finite float. """
    try:
        if value is None:
            return None
        value = float(value)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


class KOCertificateSet:
    """
    A container class for managing and visualizing a collection of `KOCertificate` instances.

    This class enables users to group multiple `KOCertificate` objects to design a comprehensive
    set of leveraged products (e.g., certificates) for analysis or comparison. If no
    `KOCertificate` instances are provided directly, the set can be initialized by specifying
    leverage parameters to automatically create products.

    Parameters
    ----------
    ko_certificates : list of KOCertificate, optional
        A list of pre-defined `KOCertificate` objects to include in the set. If not provided,
        the products will be automatically created using the specified leverage parameters.
    underlying_price_series : pd.Series, optional
        The time series of the underlying asset's price. Required if automatic product
        generation is used.
    base_price_inference_timestamp : str, optional
        List of timestamps at which to infer the base price from the desired leverage.
        Required for automatic product generation.
    n_products_per_direction : int, optional
        Number of products to generate per direction (long/short). Required if
        `ko_certificates` is not provided.
    lowest_leverage : float, optional
        The lowest leverage value to include when generating products.
    highest_leverage : float, optional
        The highest leverage value to include when generating products.

    Raises
    ------
    AttributeError
        If `ko_certificates` is not provided and required parameters for automatic
        initialization are missing.
    """

    def __init__(self,
                 ko_certificates: [KOCertificate] = None,
                 underlying_price_series: pd.Series = None,
                 base_price_inference_timestamps: [str] = None,
                 n_products_per_direction: int = None,
                 lowest_leverage: float = None,
                 highest_leverage: float = None,
                 abs_base_price_change_threshold: float = .04,
                 ):
        # private attributes:
        self._last_isin_counter = 0
        self._long_leverage_frame = self._short_leverage_frame = self._price_frame = None  # accessible through property
        self._isin_product_dict = None  # accessible through property

        if ko_certificates is not None:  # initialise products from provided list
            # convert product instances to list if necessary:
            if not isinstance(ko_certificates, list): ko_certificates = [ko_certificates]
            self._ko_certificates = ko_certificates
        else:  # or from desired leverages:
            # sanity check:
            if underlying_price_series is None or n_products_per_direction is None or lowest_leverage is None or highest_leverage is None or base_price_inference_timestamps is None:
                raise AttributeError(
                    "If no ko_certificates are provided all other arguments need to be defined for automatic product initialisation from desired leverages.")
            self._ko_certificates = self.initialise_products_from_leverage(
                underlying_price_series=underlying_price_series,
                base_price_inference_timestamps=base_price_inference_timestamps if isinstance(
                    base_price_inference_timestamps,
                    list) else [
                    base_price_inference_timestamps],
                n_products_per_direction=n_products_per_direction,
                lowest_leverage=lowest_leverage,
                highest_leverage=highest_leverage,
                abs_base_price_change_threshold=abs_base_price_change_threshold)
        # future product instances accessible through property to leverage setter for resetting _date_leverage_frame and _isin_product_dict

    def save_to_csv(self, file_path: str):
        """
        Save the current portfolio of ko_certificates to a CSV file.

        Parameters
        ----------
        file_path : str
            The path where the CSV file will be saved.
        """
        data = [
            [
                product.isin,
                product.direction,
                product.issue_date,
                product.subscription_ratio,
                product.risk_premium,
                product.date_base_price_tuple[0],
                product.date_base_price_tuple[1],
                product.date_base_price_tuple2[0],
                product.date_base_price_tuple2[1],
                product.last_scrape_date,
                product.last_scrape_base_price,
            ]
            for product in self.ko_certificates
        ]
        columns = [
            'isin',
            'direction',
            'issue_date',
            'subscription_ratio',
            'risk_premium',
            'date_base_price_tuple_0',
            'date_base_price_tuple_1',
            'date_base_price_tuple2_0',
            'date_base_price_tuple2_1',
            'last_scrape_date',
            'last_scrape_base_price',
        ]
        df = pd.DataFrame(data=data, columns=columns)
        df.to_csv(file_path, index=False)

    @classmethod
    def load_from_csv(cls, file_path: str, underlying_price_series: pd.Series):
        """
        Load a portfolio of ko_certificates from a CSV file and instantiate the KOCertificateSet.

        Parameters
        ----------
        file_path : str
            The path to the CSV file to load.
        underlying_price_series : pd.Series, optional
            The time series of the underlying asset's price to be assigned to all loaded certificates.

        Returns
        -------
        KOCertificateSet
            An instance of KOCertificateSet with the loaded certificates.

        Notes
        -----
        Backward-compatible with CSVs saved before `last_scrape_date`/`last_scrape_base_price`
        existed (SCRAPER_MIGRATION_AGENDA.md §5.2): if those columns are absent, every certificate's
        respective attribute degrades to `None` (i.e. "never really observed", same as a brand-new
        certificate on its first post-migration cycle) rather than raising.
        """
        df = pd.read_csv(file_path)
        # backward compatibility: pre-migration CSVs simply lack these bookkeeping columns:
        if 'last_scrape_date' not in df.columns:
            df['last_scrape_date'] = None
        if 'last_scrape_base_price' not in df.columns:
            df['last_scrape_base_price'] = None

        ko_certificates = []
        for _, row in df.iterrows():
            product = KOCertificate(
                isin=row['isin'],
                direction=row['direction'],
                issue_date=row['issue_date'] if isinstance(row['issue_date'], str) else None,
                subscription_ratio=row['subscription_ratio'],
                risk_premium=row['risk_premium'],
                date_base_price_tuple=(row['date_base_price_tuple_0'], row['date_base_price_tuple_1']),
                date_base_price_tuple2=(row['date_base_price_tuple2_0'], row['date_base_price_tuple2_1']),
                underlying_price_series=underlying_price_series,
                scrape_data_if_possible=False,
                last_scrape_date=row['last_scrape_date'] if isinstance(row['last_scrape_date'], str) else None,
                last_scrape_base_price=row['last_scrape_base_price'] if pd.notna(row['last_scrape_base_price']) else None,
            )
            ko_certificates.append(product)
        return cls(ko_certificates=ko_certificates)

    @classmethod
    def from_onvista_scrape(cls, onvista_frame: pd.DataFrame, underlying_price_series: pd.Series,
                            previous_set: "KOCertificateSet" = None,
                            abs_base_price_change_per_annum: float = 0.03,
                            stammdaten_fallback: bool = True,
                            subscription_ratio_tolerance: float = 0.05,
                            issue_date_offset_days: int = 50,
                            stammdaten_deadline: Union[float, None] = None,
                            ) -> ("KOCertificateSet", ScrapeReport):
        """
        Rebuilds a full KOCertificateSet from a bulk onvista scrape (SCRAPER_MIGRATION_AGENDA.md §3.2,
        §7.1), merging against `previous_set` (matched by ISIN, `KOCertificateSet.by_isin`) for:
          - base-price two-point calibration using each certificate's own real scrape history (§5.3),
          - subscription_ratio/risk_premium via the algebraic-first fallback chain (§4.2-§4.3),
          - carry-forward for certificates absent from this run's `onvista_frame` but present in
            `previous_set` (logged, not silently dropped).

        Parameters
        ----------
        onvista_frame : pd.DataFrame
            Output of `web_interaction.fetch_ko_certificates_from_onvista` (or an empty/placeholder
            frame with the same columns on a total scrape failure). One row per certificate x
            direction; expected columns: isin, direction, base_price, leverage, ask_price (all other
            columns are currently unused by this method).
        underlying_price_series : pd.Series
            The project's own underlying price series (e.g. `data_manager.non_etf_env_interp_prices`,
            the only read this migration makes of `StockPriceDataManager`, per §10). Its last value is
            `U` in §4.2's algebraic derivation, and is passed through to every constructed
            `KOCertificate`.
        previous_set : KOCertificateSet, optional
            The previously-persisted portfolio, used for ISIN-matched calibration/fallback/carry-
            forward. If None, every certificate is treated as brand-new.
        abs_base_price_change_per_annum : float, optional
            Passed to brand-new certificates' `KOCertificate` constructor (single-point fallback
            slope). Defaults to 0.03 to preserve the established production assumption
            (`workflow.py`'s prior fixed-3%-per-annum behaviour), not the class default of 0.02 (§5.4).
        stammdaten_fallback : bool, optional
            If False, never attempts a per-ISIN Stammdaten fetch even when the algebraic derivation
            looks implausible -- implausible certificates fall straight to carry-forward/drop. Mainly
            useful for tests that must not hit the network. Defaults to True.
        subscription_ratio_tolerance : float, optional
            Relative-difference tolerance for the algebraic-vs-Stammdaten cross-check (§4.4). Defaults
            to 0.05 (5%).
        issue_date_offset_days : int, optional
            Every certificate's `issue_date` is set to `now - issue_date_offset_days`, preserving
            production's existing behaviour of never using the real scraped issue date (§5.4 -- found
            to be already unused in production).

        stammdaten_deadline : float, optional
            Wall-clock epoch seconds (`time.time()`). Once passed, no further per-ISIN Stammdaten
            fetches are started; the remaining implausible certificates go straight to carry-forward/
            drop and are listed in `ScrapeReport.stammdaten_skipped_deadline_isins`. The per-ISIN
            fetches (each one a fresh Chromium launch) are where `update_portfolio` spent 15.7h on
            2026-11-12 while the machine slept, blocking the single-threaded scheduler
            (FINDINGS_LEDGER.md #75). Wall clock, not `time.monotonic()`: on macOS the monotonic clock
            stops during sleep, but the scheduler slots this protects are wall-clock times. A fetch already
            in flight is not interrupted, so the overrun is bounded by one fetch's own timeouts.
            None (default) = no limit, the previous behaviour.

        Returns
        -------
        (KOCertificateSet, ScrapeReport)
            The rebuilt set, and a report of what happened this run (feeds §6's logging/alerting
            directly, not via any global).

        Notes
        -----
        Certificates in `previous_set` but absent from `onvista_frame` this run are kept unchanged
        (their `date_base_price_tuple`/2 continue extrapolating from whatever anchors they already
        had) and counted in `ScrapeReport.n_carried_forward_missing`.

        Field-level fallback order per certificate, per run (§4.3): algebraic derivation (§4.2) is
        always attempted first; if implausible (non-finite, `subscription_ratio` outside
        `[1e-6, 100]`, or `abs(risk_premium) > ask_price`), a per-ISIN Stammdaten fetch is attempted
        (only if `stammdaten_fallback`); if that also fails/returns `None`, this ISIN's previous
        `subscription_ratio`/`risk_premium` (and, if onvista's own `base_price` was also missing this
        run, its previous base-price calibration too) are carried forward; if the certificate has no
        prior history at all, it is dropped from this cycle (`ScrapeReport.n_failed`) -- it reappears
        automatically once a later run succeeds for it, since it is re-discovered from onvista's table
        every time.
        """
        previous_by_isin = previous_set.by_isin if previous_set is not None else {}
        underlying_price = float(underlying_price_series.iloc[-1])
        today_str = datetime.today().strftime('%Y-%m-%d')
        issue_date = datetime.now() - pd.Timedelta(days=issue_date_offset_days)

        n_success = n_partial = n_failed = 0
        failed_isins, stammdaten_fallback_isins, tolerance_warnings = [], [], []
        stammdaten_skipped_deadline_isins = []
        new_certs = []
        seen_isins = set()

        for _, row in onvista_frame.iterrows():
            isin = row.get('isin')
            direction = row.get('direction')
            if isin is None or (isinstance(isin, float) and np.isnan(isin)):
                continue  # defensive: a row with no recoverable ISIN should never reach this far
            seen_isins.add(isin)
            prev_cert = previous_by_isin.get(isin)

            onvista_base_price = _finite_or_none(row.get('base_price'))
            leverage = _finite_or_none(row.get('leverage'))
            ask_price = _finite_or_none(row.get('ask_price'))

            # --- §4.2 algebraic derivation (always attempted first) ---
            subscription_ratio_alg = risk_premium_alg = None
            if onvista_base_price is not None and leverage is not None and ask_price is not None and underlying_price:
                subscription_ratio_alg = leverage * ask_price / underlying_price
                intrinsic_value_alg = abs(underlying_price - onvista_base_price) * subscription_ratio_alg
                risk_premium_alg = ask_price - intrinsic_value_alg

            # --- §4.3.2 plausibility check ---
            # risk_premium_alg = ask_price - intrinsic_value_alg is a difference of two terms of
            # similar magnitude (real premiums are ~0.1-0.7% of price, per PHASE2_IMPLEMENTATION_
            # AGENDA.md's spot checks) -- a small staleness/precision error in `underlying_price`
            # gets amplified into a large relative error (even a sign flip) in this residual, while
            # leaving it well inside a loose "<= ask_price" bound. Found live this session: 2/5
            # real ISINs cross-checked against Stammdaten had a sign-flipped algebraic risk_premium
            # that this bound did not catch. Tightened to the same 5% tolerance already used for
            # the subscription_ratio cross-check (§4.4), rather than the full price.
            plausible = (
                subscription_ratio_alg is not None and np.isfinite(subscription_ratio_alg)
                and 1e-6 <= subscription_ratio_alg <= 100
                and risk_premium_alg is not None and np.isfinite(risk_premium_alg)
                and (ask_price is None or abs(risk_premium_alg) <= subscription_ratio_tolerance * ask_price)
            )

            stammdaten_result = None
            deadline_passed = stammdaten_deadline is not None and time.time() > stammdaten_deadline
            if not plausible and stammdaten_fallback and deadline_passed:
                stammdaten_skipped_deadline_isins.append(isin)
            elif not plausible and stammdaten_fallback:
                stammdaten_fallback_isins.append(isin)
                try:
                    stammdaten_result = webint.fetch_stammdaten_from_deutsche_boerse(isin)
                except RuntimeError:
                    stammdaten_result = None  # total per-ISIN fetch failure -- fall through the chain (§4.5)

            base_price_this_cycle = onvista_base_price  # primary source for base_price is always onvista, direct (§4.1)
            outcome = None

            if plausible:
                subscription_ratio, risk_premium = subscription_ratio_alg, risk_premium_alg
                outcome = 'success'
            elif stammdaten_result is not None and stammdaten_result.get('subscription_ratio') is not None \
                    and stammdaten_result.get('risk_premium') is not None:
                subscription_ratio = stammdaten_result['subscription_ratio']
                risk_premium = stammdaten_result['risk_premium']
                if base_price_this_cycle is None and stammdaten_result.get('base_price') is not None:
                    base_price_this_cycle = stammdaten_result['base_price']
                # §4.4 cross-validation tolerance, opportunistic (both sources happen to be available here):
                if subscription_ratio_alg is not None and np.isfinite(subscription_ratio_alg) and subscription_ratio:
                    rel_diff = abs(subscription_ratio_alg - subscription_ratio) / subscription_ratio
                    if rel_diff > subscription_ratio_tolerance:
                        tolerance_warnings.append(
                            f"{isin}: algebraic subscription_ratio={subscription_ratio_alg:.6f} vs "
                            f"Stammdaten={subscription_ratio:.6f} (relative diff {rel_diff:.2%} > "
                            f"{subscription_ratio_tolerance:.0%} tolerance)")
                outcome = 'success'
            elif prev_cert is not None:
                subscription_ratio = prev_cert.subscription_ratio
                risk_premium = prev_cert.risk_premium
                outcome = 'partial'
            else:
                n_failed += 1
                failed_isins.append(isin)
                continue  # brand-new AND both sources failed -> drop this cycle (§4.3 step 6)

            # --- §5.3 base-price two-point calibration ---
            if base_price_this_cycle is not None:
                new_real = (today_str, base_price_this_cycle)
                if prev_cert is not None and prev_cert.last_scrape_date is not None \
                        and prev_cert.last_scrape_base_price is not None:
                    date_base_price_tuple = (prev_cert.last_scrape_date, prev_cert.last_scrape_base_price)
                    date_base_price_tuple2 = new_real
                else:
                    date_base_price_tuple = new_real
                    date_base_price_tuple2 = None
                last_scrape_date, last_scrape_base_price = new_real
            elif prev_cert is not None:
                # base_price itself unresolved this cycle (onvista's own was missing and Stammdaten
                # either wasn't tried or didn't supply one either) -- carry forward whatever
                # calibration anchors the certificate already had, same spirit as §4.3 step 5 (this
                # specific case -- base_price itself needing carry-forward while ratios were
                # resolvable -- is not spelled out verbatim in §4.1's table; documented here as the
                # resolution chosen for it):
                date_base_price_tuple = prev_cert.date_base_price_tuple
                date_base_price_tuple2 = prev_cert.date_base_price_tuple2
                last_scrape_date = prev_cert.last_scrape_date
                last_scrape_base_price = prev_cert.last_scrape_base_price
                outcome = 'partial'
            else:
                # brand-new certificate with resolvable ratios but no base_price at all -- cannot be
                # priced without a base_price anchor, so treat like any other total failure for it:
                n_failed += 1
                failed_isins.append(isin)
                continue

            if outcome == 'success':
                n_success += 1
            else:
                n_partial += 1

            new_cert = KOCertificate(
                underlying_price_series=underlying_price_series,
                isin=isin,
                risk_premium=risk_premium,
                subscription_ratio=subscription_ratio,
                date_base_price_tuple=date_base_price_tuple,
                date_base_price_tuple2=date_base_price_tuple2,
                abs_base_price_change_per_annum=abs_base_price_change_per_annum,
                issue_date=issue_date,
                direction=direction,
                scrape_data_if_possible=False,
                last_scrape_date=last_scrape_date,
                last_scrape_base_price=last_scrape_base_price,
            )
            if new_cert.date_base_price_tuple2 is None:
                # brand-new certificate, single real point only (§5.3's else branch): accessing
                # base_price_series is what lazily synthesizes and caches the second calibration
                # point from abs_base_price_change_per_annum -- merely reading the
                # date_base_price_tuple2 *property* does not trigger this side effect. Force it now
                # so KOCertificateSet.save_to_csv (which reads date_base_price_tuple2 directly,
                # without ever touching base_price_series first) never sees None.
                #
                # Pre-existing class quirk (not introduced by this migration, but newly triggered by
                # constructing with date_base_price_tuple set and date_base_price_tuple2=None at the
                # same time): the date_base_price_tuple2 setter unconditionally resets
                # _base_price_change_per_annum back to None whenever date_base_price_tuple is already
                # set, discarding the abs_base_price_change_per_annum just passed to the constructor
                # above -- re-set it explicitly before the lazy synthesis reads it, or
                # base_price_change_per_annum raises ValueError instead of using the intended default.
                new_cert.base_price_change_per_annum = abs_base_price_change_per_annum
                _ = new_cert.base_price_series
            new_certs.append(new_cert)

        # certificates present before but absent from this run's onvista_frame: kept unchanged (§7.1):
        n_carried_forward_missing = 0
        for isin, prev_cert in previous_by_isin.items():
            if isin not in seen_isins:
                new_certs.append(prev_cert)
                n_carried_forward_missing += 1

        report = ScrapeReport(
            n_total_candidates=len(onvista_frame),
            n_success=n_success,
            n_partial=n_partial,
            n_carried_forward_missing=n_carried_forward_missing,
            n_failed=n_failed,
            failed_isins=failed_isins,
            stammdaten_fallback_isins=stammdaten_fallback_isins,
            tolerance_warnings=tolerance_warnings,
            stammdaten_skipped_deadline_isins=stammdaten_skipped_deadline_isins,
        )
        return cls(ko_certificates=new_certs), report

    def plot_leverages(self, plot_size=(15, 10), leverage_lim=(0, 10), show_legend=False):
        """
        Plot the leverage development over time for all products in the set.

        Leverage time series are displayed separately for long and short products.

        Parameters
        ----------
        plot_size : tuple of int, default (15, 10)
            The size of the plot in inches (width, height).
        leverage_lim : tuple of float, default (0, 10)
            The y-axis limits for the leverage plot.

        Returns
        -------
        None
        """
        fig, (long_ax, short_ax) = plt.subplots(2, 1, figsize=plot_size)

        # split by direction:
        long_list = [product for product in self.ko_certificates if product.direction == 'long']
        short_list = [product for product in self.ko_certificates if product.direction == 'short']

        for ax, product_list in zip([long_ax, short_ax], [long_list, short_list]):
            # prepare list of colors:
            cmap = plt.get_cmap('hsv')
            colors = cmap(np.linspace(0, 1, len(product_list)))

            for product, color in zip(product_list, colors):
                # plot each leverage:
                ax.plot(product.date_index, product.leverage_series, color=color,
                        label=f"{product.isin if product.isin is not None else 'ISIN not provided'}")

            # formatting
            if show_legend: ax.legend(loc='upper left')
            ax.set_ylabel('Leverage [x]')
            ax.set_xlabel('Date')
            ax.set_ylim(leverage_lim)
            ax.grid(color='grey')
        long_ax.set_title('Long Products')
        short_ax.set_title('Short Products')
        fig.tight_layout()

    # auxiliary method
    def _generate_new_isin(self, direction: Literal["long", "short"] = None) -> str:
        """ Generate new artificial ISIN while preventing duplicates. """
        if self._last_isin_counter > 9999: self._last_isin_counter = 0  # reset counter upon max displayable int
        new_isin = f"ARTIF{('LO' if direction == 'long' else 'SH') if direction is not None else '00'}{str(self._last_isin_counter).zfill(4)}"
        self._last_isin_counter += 1
        return new_isin

    def initialise_products_from_leverage(self, underlying_price_series: pd.Series,
                                          base_price_inference_timestamps: [str],
                                          n_products_per_direction: int = 5, lowest_leverage: float = 1.0,
                                          highest_leverage: float = 5.0,
                                          fix_initial_knockouts=True, abs_base_price_change_threshold: float = .04,
                                          issue_date: str = None) -> [KOCertificate]:
        """
        Generate a list of `KOCertificate` instances based on specified leverage settings.

        This method creates both long and short products with evenly spaced leverage values
        between `lowest_leverage` and `highest_leverage`. Each product's base price is
        inferred from its desired leverage at the specified timestamp.

        Parameters
        ----------
        underlying_price_series : pd.Series
            The time series of the underlying asset's price.
        base_price_inference_timestamps : [str]
            List of timestamps at which to infer the base price from the desired leverage.
        n_products_per_direction : int, default 5
            The number of products to create for each direction (long and short).
        lowest_leverage : float, default 1.0
            The lowest leverage value for generated products.
        highest_leverage : float, default 5.0
            The highest leverage value for generated products.

        Returns
        -------
        list of KOCertificate
            A list of initialized `KOCertificate` instances with desired leverages.
        """
        # direction and leverage lists:
        desired_directions = ['long'] * n_products_per_direction + ['short'] * n_products_per_direction
        desired_leverages = list(np.linspace(lowest_leverage, highest_leverage, n_products_per_direction)) * 2

        # initialise product list:
        product_list = []
        # iterate over timestamps at which to guarantee leverages, i.e. initialise base prices:
        for base_price_inference_timestamp in base_price_inference_timestamps:
            # initialise products
            temp_product_list = [KOCertificate(underlying_price_series=underlying_price_series,
                                               isin=self._generate_new_isin(direction=dir),
                                               scrape_data_if_possible=False, direction=dir, issue_date=issue_date) for
                                 dir in desired_directions]
            # infer base price from leverages at base_price:
            for ind, (product, leverage) in enumerate(tqdm(zip(temp_product_list, desired_leverages))):
                product.get_base_price_from_leverage(date=base_price_inference_timestamp, leverage=leverage,
                                                     use_as_1st_base_price_tuple=True)

                # parametrise base price development:
                if fix_initial_knockouts:
                    product.fix_initial_knockout()  # resolves initial KOs, does nothing if no initial KO
                if abs_base_price_change_threshold is not None:  # if (often from resolving initial KOs) the base price change is too steep:
                    if np.abs(product.base_price_change_per_annum) > abs_base_price_change_threshold:
                        product.enforce_base_price_increase_per_annum(abs_base_price_change_threshold)  # adjust such

            product_list += temp_product_list  # append to product list

        return product_list

    def get_product_from_leverage_span(self, date: str, direction: Literal['long', 'short'],
                                       leverage_span: (int, int),
                                       return_all=False,
                                       search_ascending=True) -> Union[str, KOCertificate]:

        """ Search for product with the smallest (if search_ascending) leverage inside leverage_span. Raises KeyError if no produt found. """
        # utilise pre-computed leverage frame across time and products:
        frame = self.long_leverage_frame if direction == 'long' else self.short_leverage_frame
        leverages = frame.loc[date, :]  # select specified date
        candidates = leverages.loc[
            (leverages >= leverage_span[0]) & (leverages <= leverage_span[1])]  # leverage span condition
        if len(candidates) == 0: raise KeyError("No product with respective leverage found!")

        # select product with the smallest leverage inside span:
        if not return_all:
            isin = candidates.sort_values(ascending=search_ascending).index[0]
            return isin
        else:  # if all isins should be returned:
            isins = list(candidates.sort_values(ascending=search_ascending).index)
            if not isinstance(isins, list): isins = [isins]
            return isins

    @staticmethod
    def _leverage_span_tuples(leverage_categories: [float], include_open_leverage_category: bool) -> list:
        """
        Shared bucket-construction logic, factored out of `_check_leverage_availability_per_row` so
        `check_current_leverage_coverage` (2026-08-03) uses the exact same bucket boundaries as the
        historical availability check, rather than a second, potentially drifting definition.
        """
        span_tuples = [(start, np.inf if ind + 1 == len(leverage_categories) else leverage_categories[ind + 1])
                      for ind, start in enumerate(leverage_categories)]
        if not include_open_leverage_category:
            span_tuples = span_tuples[:-1]
            leverage_categories = leverage_categories[:-1]
        return list(zip(leverage_categories, span_tuples))

    def check_current_leverage_coverage(self, date, leverage_categories: [float] = (1.0, 2.0, 3.0, 4.0, 5.0),
                                        include_open_leverage_category: bool = False) -> pd.DataFrame:
        """
        Report, for every (direction, leverage bucket) combination an agent's action space could
        produce, whether at least one currently tradeable certificate covers it right now -- and
        which ISIN, using the exact same `get_product_from_leverage_span` matching logic the live
        trading step itself uses (2026-08-03, DASHBOARD_AGENDA.md follow-up + live-gap-filling
        workflow). This is the single source of truth both the dashboard's coverage view and
        `workflow.py`'s `ensure_leverage_coverage` are built on, so "covered" always means exactly
        "the agent could actually execute a recommendation in this bucket today."

        Parameters
        ----------
        date
            Timestamp to check coverage at (typically `env.current_step_timestamp`, i.e. "now").
        leverage_categories : list of float, optional
            Bucket lower bounds, matching `RLTradingEnv.leverage_categories`. Defaults to the
            production config (1,2,3,4,5).
        include_open_leverage_category : bool, optional
            Whether the last bucket is open-ended (up to inf) rather than dropped, matching
            `RLTradingEnv.include_open_leverage_category`. Defaults to False (production config).

        Returns
        -------
        pd.DataFrame
            One row per (direction, leverage_category): columns `direction`, `leverage_category`,
            `leverage_span`, `covered` (bool), `isin` (str or None if uncovered).
        """
        bucket_specs = self._leverage_span_tuples(list(leverage_categories), include_open_leverage_category)
        rows = []
        for direction in ('long', 'short'):
            for category, span in bucket_specs:
                try:
                    isin = self.get_product_from_leverage_span(date=date, direction=direction, leverage_span=span)
                    covered, matched_isin = True, isin
                except KeyError:
                    covered, matched_isin = False, None
                rows.append({'direction': direction, 'leverage_category': category, 'leverage_span': span,
                            'covered': covered, 'isin': matched_isin})
        return pd.DataFrame(rows)

    @staticmethod
    def _check_leverage_availability_per_row(row: pd.Series, leverage_categories: [float] = None,
                                             include_open_leverage_category: bool = False,
                                             # if True, last category is open to inf.
                                             ) -> pd.Series:
        """ To be applied via pd.DataFrame.apply(axis='columns') to each row of the leverage_frame. """
        # construct leverage categories to check (shared with check_current_leverage_coverage, 2026-08-03):
        if leverage_categories is None: leverage_categories = [1.0, 2.0, 3.0, 4.0, 5.0]
        bucket_specs = KOCertificateSet._leverage_span_tuples(leverage_categories, include_open_leverage_category)
        leverage_categories = [category for category, _ in bucket_specs]

        # derive unique leverages:
        unique_leverages = pd.Series(row.unique())

        # return series with Bool whether leverage is available per category:
        availabilities = [len(unique_leverages.loc[(upper > unique_leverages) & (unique_leverages > lower)]) != 0 for
                          _, (lower, upper) in bucket_specs]
        return pd.Series(index=leverage_categories, data=availabilities)

    def get_leverage_availability(self, product_type: Literal["long", "short"],
                                  hour_minute_to_check: (int, int) = None,
                                  since_date: pd.Timestamp = None,
                                  leverage_categories: [float] = None,
                                  include_open_leverage_category: bool = False,
                                  # if True, last category is open to inf.
                                  verbose=True) -> pd.DataFrame:
        """ Check leverage product availability along each time step (rows) and leverage_category (columns). """
        # select leverage_frame based on direction:
        if product_type == "long":
            frame = self.long_leverage_frame
        elif product_type == "short":
            frame = self.short_leverage_frame

        # select timestamps to be scrutinized:
        if hour_minute_to_check is not None:
            frame = frame.loc[
                (frame.index.hour == hour_minute_to_check[0]) & (frame.index.minute == hour_minute_to_check[1])]
        if since_date is not None: frame = frame.loc[frame.index >= since_date]

        # check leverage availabilities:
        avail_frame = frame.apply(func=self._check_leverage_availability_per_row, axis='columns',
                                  # function args:
                                  leverage_categories=leverage_categories,
                                  include_open_leverage_category=include_open_leverage_category)

        # print statement:
        if verbose:
            for column in avail_frame:
                try:
                    availability_percent = avail_frame[column].value_counts()[True] / len(avail_frame) * 100
                except KeyError:
                    availability_percent = 0
                print(f'Availability of {product_type}s with leverage >{column}:', availability_percent, "%")

        return avail_frame

    def update_all_price_series(self, price_series: pd.Series):
        """ Iterates through all ko_certificates and updates underlying_price_series. """
        for product in self.ko_certificates:
            product.underlying_price_series = price_series
        # reset pre-calculated attributes:
        self._long_leverage_frame = None; self._short_leverage_frame = None; self._price_frame = None

    ######### Properties #######
    @property
    def ko_certificates(self) -> [KOCertificate]:
        """ List of included ko_certificates. Changing resets private attributes _date_leverage_frame and _isin_product_dict. """
        return self._ko_certificates

    @ko_certificates.setter
    def ko_certificates(self, value: [KOCertificate]):
        self._ko_certificates = value
        self._isin_product_dict = None
        self._long_leverage_frame = self._short_leverage_frame = self._price_frame = None

    @property
    def by_isin(self) -> {str: KOCertificate}:
        """ Locate product from set by ISIN. """
        if self._isin_product_dict is None:
            self._isin_product_dict = {product.isin: product for product in self.ko_certificates}
        return self._isin_product_dict

    @property
    def price_frame(self) -> pd.DataFrame:
        """ Dataframe with all product's prices by date (rows) and product-isin (columns). """
        if self._price_frame is None:
            self._price_frame = pd.DataFrame(
                {product.isin: product.price_series for product in self.ko_certificates})
        return self._price_frame

    @property
    def long_leverage_frame(self) -> pd.DataFrame:
        """ Dataframe with long products' leverages by date (rows) and product-isin (columns). """
        if self._long_leverage_frame is None:
            self._long_leverage_frame = pd.DataFrame(
                {product.isin: product.leverage_series for product in self.ko_certificates if
                 product.direction == 'long'})
            self._long_leverage_frame.fillna(0,
                                             inplace=True)  # na arises if issue date is later than considered timestamp, 0 is used as identifier that product isn't available (either KO or not yet issued)
        return self._long_leverage_frame

    @property
    def short_leverage_frame(self) -> pd.DataFrame:
        """ Dataframe with short products' leverages by date (rows) and product-isin (columns). """
        if self._short_leverage_frame is None:
            self._short_leverage_frame = pd.DataFrame(
                {product.isin: product.leverage_series for product in self.ko_certificates if
                 product.direction == 'short'})
            self._short_leverage_frame.fillna(0,
                                              inplace=True)  # na arises if issue date is later than considered timestamp, 0 is used as identifier that product isn't available (either KO or not yet issued)
        return self._short_leverage_frame

    @property
    def leverage_frame(self) -> pd.DataFrame:
        """ Dataframe with all products' leverages by date (rows) and product-isin (columns). """
        return pd.concat([self.long_leverage_frame, self.short_leverage_frame], axis='columns')