"""Parquet warehouse I/O with an allowlist at the read boundary."""

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .pit import PUBLIC_TABLES


def read_warehouse(
    root: str | Path,
    tables: Iterable[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Read public files from a warehouse directory."""
    directory = Path(root)
    if not directory.is_dir():
        raise FileNotFoundError(f"Warehouse directory does not exist: {directory}")
    if tables is None:
        names = sorted(name for name in PUBLIC_TABLES if (directory / f"{name}.parquet").is_file())
    else:
        names = list(tables)
        forbidden = set(names) - PUBLIC_TABLES
        if forbidden:
            raise PermissionError(
                f"Tables outside the public warehouse contract: {sorted(forbidden)}"
            )
    return {name: pd.read_parquet(directory / f"{name}.parquet") for name in names}


def write_warehouse(tables: Mapping[str, pd.DataFrame], root: str | Path) -> None:
    """Write one complete file at a time; the warehouse can include the profile trap."""
    forbidden = set(tables) - PUBLIC_TABLES - {"org_profile_current"}
    if forbidden:
        raise PermissionError(f"Unsupported warehouse tables: {sorted(forbidden)}")
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        with NamedTemporaryFile(
            dir=directory, prefix=f".{name}.", suffix=".parquet", delete=False
        ) as file:
            temporary = Path(file.name)
        try:
            table.to_parquet(temporary, index=False)
            os.replace(temporary, directory / f"{name}.parquet")
        finally:
            temporary.unlink(missing_ok=True)
