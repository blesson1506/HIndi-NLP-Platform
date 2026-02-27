"""
Storage utilities — Parquet/Arrow I/O with incremental writes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.core.logger import get_logger

log = get_logger(__name__)


def save_parquet(
    df: pd.DataFrame,
    path: Union[str, Path],
    compression: str = "snappy",
    row_group_size: int = 50000,
) -> Path:
    """Save DataFrame as Parquet with compression."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression=compression, row_group_size=row_group_size)
    log.info(f"Saved {len(df):,} rows to [bold]{path.name}[/bold]")
    return path


def load_parquet(
    path: Union[str, Path],
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load Parquet file into DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    table = pq.read_table(path, columns=columns)
    df = table.to_pandas()
    log.info(f"Loaded {len(df):,} rows from [bold]{path.name}[/bold]")
    return df


def append_parquet(
    df: pd.DataFrame,
    path: Union[str, Path],
    compression: str = "snappy",
) -> Path:
    """Append to existing Parquet file or create new one."""
    path = Path(path)
    if path.exists():
        existing = load_parquet(path)
        df = pd.concat([existing, df], ignore_index=True)
    return save_parquet(df, path, compression=compression)


def save_parquet_shards(
    df: pd.DataFrame,
    directory: Union[str, Path],
    shard_size: int = 50000,
    prefix: str = "shard",
    compression: str = "snappy",
) -> List[Path]:
    """Split DataFrame into shards and save as separate Parquet files."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(0, len(df), shard_size):
        shard = df.iloc[i : i + shard_size]
        shard_path = directory / f"{prefix}_{i // shard_size:04d}.parquet"
        save_parquet(shard, shard_path, compression=compression)
        paths.append(shard_path)
    log.info(f"Saved {len(paths)} shards to [bold]{directory}[/bold]")
    return paths


def load_parquet_dir(
    directory: Union[str, Path],
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load all Parquet files from a directory into a single DataFrame."""
    directory = Path(directory)
    files = sorted(directory.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files in {directory}")
    dfs = [load_parquet(f, columns=columns) for f in files]
    combined = pd.concat(dfs, ignore_index=True)
    log.info(f"Combined {len(files)} shards → {len(combined):,} total rows")
    return combined


def get_parquet_metadata(path: Union[str, Path]) -> Dict:
    """Get metadata about a Parquet file without loading it."""
    path = Path(path)
    meta = pq.read_metadata(path)
    return {
        "num_rows": meta.num_rows,
        "num_columns": meta.num_columns,
        "num_row_groups": meta.num_row_groups,
        "serialized_size": meta.serialized_size,
        "schema": str(meta.schema),
    }
