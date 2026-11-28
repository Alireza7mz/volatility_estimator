


from datetime import datetime, timezone
from pathlib import Path
from dateutil.relativedelta import relativedelta

import dukascopy_python
from dukascopy_python.instruments import (
    INSTRUMENT_FX_MAJORS_EUR_USD,
    INSTRUMENT_FX_MAJORS_GBP_USD,
    INSTRUMENT_FX_MAJORS_USD_JPY
)

import pyarrow as pa
import pyarrow.parquet as pq

RAW_DIR = Path("/Users/alireza/Documents/data/gbp/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)



# 1. The function is defined cleanly without extra default values
def download_monthly_ticks(symbol, start_year, start_month, end_year, end_month):
  current = datetime(start_year, start_month, 1, tzinfo=timezone.utc)
  end = datetime(end_year, end_month, 1, tzinfo=timezone.utc)

  now_utc = datetime.now(timezone.utc)
  current_year_month = (now_utc.year, now_utc.month)

  print(f"[Downloader] Starting pipeline for {symbol}...")

  while current <= end:
    year = current.year
    month = current.month
    filename = RAW_DIR / f"{symbol}_{year}_{month:02d}.parquet"

    is_current_month = (year, month) == current_year_month

    if filename.exists() and not is_current_month:
      print(f"[Skip] Past month {filename.name} already exists and is complete.")
      current += relativedelta(months=1)
      continue

    if filename.exists() and is_current_month:
      print(
          f"[Update] Current active month {filename.name} detected."
          " Refreshing..."
      )
      filename.unlink()

    month_start = current
    next_month = current + relativedelta(months=1)
    month_end = next_month - relativedelta(seconds=1)  # Small fix to calculate month end

    print(f"[Download] Fetching ticks for {year}-{month:02d}...")

    try:
      df_raw = dukascopy_python.fetch(
          instrument=INSTRUMENT_FX_MAJORS_GBP_USD,
          interval=dukascopy_python.INTERVAL_TICK,
          offer_side=dukascopy_python.OFFER_SIDE_BID,
          start=month_start,
          end=month_end,
      )

      if df_raw.empty:
        print(f"[Warning] No data found for {year}-{month:02d}.")
        current = next_month
        continue

      table = pa.Table.from_pandas(df_raw)
      pq.write_table(table, filename, compression="zstd")

      print(f"[Success] Saved {len(df_raw):,} ticks to {filename.name}")

    except Exception as e:
      print(f"[Error] Failed to download {year}-{month:02d}: {e}")

    current = next_month





# 2. Full control over the time range and symbols is done only in this section
if __name__ == "__main__":
  download_monthly_ticks(
      symbol="GBPUSD",
      start_year=2012,
      start_month=5, 
      end_year=2020,
      end_month=12,  
  )

