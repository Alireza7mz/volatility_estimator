



# data_loader.py
import duckdb
from config import get_raw_csv_files, MICRO_TICKS_DIR, ASSETS


def load_and_cache_raw_ticks(symbol: str = "EURUSD") -> None:
    """
    Load raw files (CSV or Parquet) using DuckDB.
    Converts timestamps to UTC (drops TZ info), scales volumes (millions -> units),
    deduplicates, sorts, and exports to compressed Parquet.
    """
    csv_files = get_raw_csv_files()
    
    if not csv_files:
        raise FileNotFoundError(f"[DataLoader] No raw files found in the raw directory!")

    is_parquet = csv_files[0].suffix.lower() == ".parquet"
    file_format = "Parquet" if is_parquet else "CSV"
    
    print(f"[DataLoader] Reading {len(csv_files)} raw {file_format} files for {symbol} with DuckDB...")

    file_list = [f.as_posix() for f in csv_files]
    output_path = (MICRO_TICKS_DIR / f"{symbol}_raw_ticks.parquet").as_posix()

    reader = "read_parquet" if is_parquet else "read_csv_auto"
    
    if is_parquet:
        read_query = f"SELECT * FROM {reader}({file_list}, union_by_name=True)"
    else:
        read_query = f"SELECT * FROM {reader}({file_list}, header=True, union_by_name=True)"

    # DuckDB Query: Stream -> Convert TZ to UTC -> Cast to raw TIMESTAMP -> Scale -> Deduplicate -> Sort -> Parquet
    query = f"""
        COPY (
            SELECT DISTINCT ON (timestamp)
                timestamp,
                bid,
                ask,
                bid_size,
                ask_size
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
            ORDER BY timestamp ASC
        )
        TO '{output_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """

    con = duckdb.connect()
    con.execute(query)
    con.close()

    print(f"[DataLoader] L1 checkpoint successfully built at: {output_path}")


if __name__ == "__main__":
    for asset in ASSETS:
        load_and_cache_raw_ticks(asset)
        print(f"L1 checkpoint built for {asset}")