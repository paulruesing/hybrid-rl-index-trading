"""Shared setup for the 2026-10-11 pure-DAX agent benchmark. Read-only w.r.t. production state:
builds a StockPriceDataManager with workflow.py's exact kwargs but never calls update()/download."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import warnings; warnings.filterwarnings('ignore')
from src.pipeline.preprocessing import StockPriceDataManager

DATA = ROOT / 'data'
OUT = DATA / 'backtests' / '2026-10-11 pure_dax_agent_benchmark'
RESEARCH_MODELS = DATA / 'research_models' / '2026-10-11_pure_dax_benchmark'
SAVED_MODELS = DATA / 'saved_models'

def make_data_manager():
    # verbatim from src/workflow.py (2026-10-11), minus the API key (never used: no download is called)
    return StockPriceDataManager(ticker_symbol='DAX',
                                 download_dir=DATA / 'minutely_price_downloads',
                                 interpolated_files_dir=DATA / 'interpolated_prices_dax',
                                 alpha_vantage_api_key='UNUSED',
                                 env_sampling_rate_minutes=60,
                                 price_source='dukascopy_index',
                                 is_etf_price_data=False,
                                 manual_operating_h_tuple=(9, 18),
                                 include_scraped_downloads=False,
                                 scrape_raw_download_dir=DATA / 'scraped_raw_downloads_archive',
                                 intraday_download_dir=DATA / 'intraday_price_downloads_dax',
                                 use_sql_price_store=True)
