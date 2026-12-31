"""Build data/ercot_15min_2025-12_2026-11.csv.gz from ERCOT's "Interval Generation by
Fuel" workbooks: MWh per 15-minute interval and fuel for 365 days. The file is already
in the repository, so this is only needed to rebuild it (`pip install openpyxl`).

The workbooks are updated as settlements become final (October and November 2026 were
still initial when this file was built), so a rebuild can differ slightly.
"""
import io
import urllib.request

import pandas as pd

BOOKS = {'https://www.ercot.com/files/docs/2025/02/07/IntGenbyFuel2025.xlsx': ['Dec'],
         'https://www.ercot.com/files/docs/2026/02/09/IntGenbyFuel2026.xlsx':
         ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov']}
OUT = 'data/ercot_15min_2025-12_2026-11.csv.gz'


def month(sheet):
    """One month as rows of (date, interval) in clock order, one column per fuel."""
    cols = [str(c) for c in sheet.columns]
    # November lists the repeated hour in extra columns at the end; it follows 2:00
    first = cols.index('0:15')
    times = [c for c in cols[first:] if 'DST' not in c]
    extra = [c for c in cols[first:] if 'DST' in c]
    order = times[:8] + extra + times[8:]
    sheet.columns = cols
    long = sheet.melt(['Date', 'Fuel'], order, 'interval', 'mwh').dropna(subset=['mwh'])
    long['pos'] = long.interval.map({c: i for i, c in enumerate(order)})
    wide = long.pivot(index=['Date', 'pos'], columns='Fuel', values='mwh').astype(float)
    return wide.reset_index()


def main():
    parts = []
    for url, months in BOOKS.items():
        book = urllib.request.urlopen(url, timeout=120).read()
        for sheet in pd.read_excel(io.BytesIO(book), sheet_name=months).values():
            parts.append(month(sheet))
    df = pd.concat(parts, ignore_index=True)
    df['Date'] = pd.to_datetime(df.Date).dt.date
    df['pos'] = df.groupby('Date').cumcount()
    df = df.rename(columns={'Date': 'date', 'pos': 'interval'}).round(1)
    assert df.date.nunique() == 365 and not df.isna().any().any()
    df.to_csv(OUT, index=False, compression={'method': 'gzip', 'mtime': 0})
    print(OUT, len(df), 'intervals')


if __name__ == '__main__':
    main()
