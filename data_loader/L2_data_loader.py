



# data_loader.py
import shutil

import duckdb
from config import get_raw_csv_files, MICRO_TICKS_DIR, ASSETS


# ---- Resource limits (tune to your machine) ----
MEMORY_LIMIT = "4GB"   # DuckDB spills to disk above this instead of using ~80% of RAM (its default)
THREADS = None         # None = all cores; set e.g. 4 to lower CPU / memory pressure


def load_and_cache_raw_ticks(symbol: str = "EURUSD") -> None:
    """
    Load raw files (CSV or Parquet) using DuckDB.
    Converts timestamps to UTC (drops TZ info), scales volumes (millions -> units),
    deduplicates, sorts, and exports to compressed Parquet, one file per UTC month:

        MICRO_TICKS_DIR / "<symbol>_raw_ticks" / "<symbol>_YYYY_MM.parquet"

    Memory strategy (peak RAM ~ one month of ticks, never the whole history):
      Pass 1: streaming split. Raw files -> same conversion/scaling -> temporary Parquet
              partitioned by month. No sort and no dedup here, so nothing big is held in RAM.
      Pass 2: for each month, DISTINCT ON (timestamp) + ORDER BY timestamp -> final monthly file.
    A timestamp belongs to exactly one month, so deduplicating and sorting month by month
    gives the same rows as one global dedup + sort.
    """
    csv_files = get_raw_csv_files()

    if not csv_files:
        raise FileNotFoundError(f"[DataLoader] No raw files found in the raw directory!")

    is_parquet = csv_files[0].suffix.lower() == ".parquet"
    file_format = "Parquet" if is_parquet else "CSV"

    print(f"[DataLoader] Reading {len(csv_files)} raw {file_format} files for {symbol} with DuckDB...")

    file_list = [f.as_posix() for f in csv_files]

    output_dir = MICRO_TICKS_DIR / f"{symbol}_raw_ticks"        # final monthly files live here (only them)
    staging_dir = MICRO_TICKS_DIR / f"_staging_{symbol}"        # temporary, deleted at the end
    spill_dir = MICRO_TICKS_DIR / f"_duckdb_tmp_{symbol}"       # DuckDB spill-to-disk area, deleted at the end

    output_dir.mkdir(parents=True, exist_ok=True)
    spill_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(staging_dir, ignore_errors=True)              # DuckDB needs an empty / non-existent target

    reader = "read_parquet" if is_parquet else "read_csv_auto"

    if is_parquet:
        read_query = f"SELECT * FROM {reader}({file_list}, union_by_name=True)"
    else:
        read_query = f"SELECT * FROM {reader}({file_list}, header=True, union_by_name=True)"

    # Pass 1 query: Stream -> Convert TZ to UTC -> Cast to raw TIMESTAMP -> Scale -> Parquet partitioned by month
    split_query = f"""
        COPY (
            SELECT
                timestamp,
                bid,
                ask,
                bid_size,
                ask_size,
                year(timestamp)  AS tick_year,
                month(timestamp) AS tick_month
            FROM (
                SELECT
                    -- Force timezone to UTC, then cast to plain TIMESTAMP (removes TZ offset completely)
                    CAST(timezone('UTC', timestamp) AS TIMESTAMP) AS timestamp,
                    TRY_CAST(bidPrice AS DOUBLE) AS bid,
                    TRY_CAST(askPrice AS DOUBLE) AS ask,
                    -- Scale volume from millions to units
                    TRY_CAST(bidVolume AS DOUBLE) * 1000000 AS bid_size,
                    TRY_CAST(askVolume AS DOUBLE) * 1000000 AS ask_size
                FROM ({read_query})
            )
            WHERE timestamp IS NOT NULL
        )
        TO '{staging_dir.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (tick_year, tick_month))
    """

    con = duckdb.connect()
    try:
        con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
        con.execute(f"SET temp_directory='{spill_dir.as_posix()}'")
        if THREADS:
            con.execute(f"SET threads={int(THREADS)}")

        # ---- Pass 1: split by month (streaming, no sort -> insertion order is irrelevant) ----
        print(f"[DataLoader] Pass 1/2: converting and splitting by month for {symbol}...")
        con.execute("SET preserve_insertion_order=false")
        con.execute(split_query)
        con.execute("SET preserve_insertion_order=true")

        months = sorted(
            (int(d.parent.name.split("=")[1]), int(d.name.split("=")[1]), d)
            for d in staging_dir.glob("tick_year=*/tick_month=*")
        )
        if not months:
            raise RuntimeError(f"[DataLoader] No valid rows found for {symbol} after conversion!")

        # ---- Pass 2: per month -> Deduplicate -> Sort -> Parquet ----
        print(f"[DataLoader] Pass 2/2: deduplicating and sorting {len(months)} months...")
        for year, month, month_dir in months:
            final_path = output_dir / f"{symbol}_{year}_{month:02d}.parquet"
            tmp_path = final_path.with_suffix(".parquet.tmp")   # written first, renamed when complete

            month_query = f"""
                COPY (
                    SELECT DISTINCT ON (timestamp)
                        timestamp,
                        bid,
                        ask,
                        bid_size,
                        ask_size
                    FROM read_parquet('{month_dir.as_posix()}/*.parquet')
                    ORDER BY timestamp ASC
                )
                TO '{tmp_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
            n_rows = con.execute(month_query).fetchone()[0]
            tmp_path.replace(final_path)
            print(f"[DataLoader]   {year}-{month:02d}: {n_rows:,} ticks -> {final_path.name}")
    finally:
        con.close()
        shutil.rmtree(staging_dir, ignore_errors=True)
        shutil.rmtree(spill_dir, ignore_errors=True)

    print(f"[DataLoader] L1 checkpoint successfully built at: {output_dir.as_posix()}")


if __name__ == "__main__":
    for asset in ASSETS:
        load_and_cache_raw_ticks(asset)
        print(f"L1 checkpoint built for {asset}")