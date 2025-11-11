"""Download streamflow data from USGS Water Services API.

Functions
---------
download_usgs_data(site_id, start_date, end_date, output_path, parameter='00060')
    Download daily discharge data for a USGS site and save as CSV.
"""
from __future__ import annotations
import os
import requests
import pandas as pd
from typing import Optional


def download_usgs_data(site_id: str, start_date: str, end_date: str, output_path: str, parameter: str = "00060") -> str:
    """Download discharge data from USGS and save to CSV.

    Parameters
    ----------
    site_id : str
        USGS site identifier (e.g., '01646500').
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.
    output_path : str
        Path (file) to save CSV to. Parent dir will be created if needed.
    parameter : str
        USGS parameter code. '00060' is discharge (cfs) by default.

    Returns
    -------
    str
        Path to saved CSV file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    url = "https://waterservices.usgs.gov/nwis/dv/"
    params = {
        "format": "json",
        "sites": site_id,
        "startDT": start_date,
        "endDT": end_date,
        "parameterCd": parameter,
        "siteStatus": "all",
    }

    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    # navigate JSON to extract time series
    try:
        timeseries = data["value"]["timeSeries"][0]
    except Exception as e:
        raise RuntimeError("Failed to parse USGS response; check site and dates") from e

    # build DataFrame
    name = timeseries.get("sourceInfo", {}).get("siteName", site_id)
    values = timeseries.get("values", [])[0].get("value", [])
    df = pd.DataFrame(values)
    # expected fields: 'dateTime', 'value'
    df = df.rename(columns={"dateTime": "datetime", "value": "discharge"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    # Remove timezone if present, otherwise keep as-is
    if df["datetime"].dt.tz is not None:
        df["datetime"] = df["datetime"].dt.tz_convert(None)
    df["discharge"] = pd.to_numeric(df["discharge"], errors="coerce")
    df = df.set_index("datetime").sort_index()

    df.to_csv(output_path)
    return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download USGS daily discharge (streamflow) data")
    parser.add_argument("--site", default="01646500", help="USGS site id (default 01646500)")
    parser.add_argument("--start", default="2010-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default="2020-12-31", help="End date YYYY-MM-DD")
    parser.add_argument("--out", default=os.path.join("..", "data", "raw_usgs_01646500_2010_2020.csv"), help="Output CSV path")
    args = parser.parse_args()
    out = download_usgs_data(args.site, args.start, args.end, os.path.abspath(args.out))
    print(f"Saved USGS data to: {out}")
