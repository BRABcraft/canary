"""Real hourly weather from the nearest airport station, lined up with clock hours.

Source: Iowa Environmental Mesonet's archive of US airport (ASOS/AWOS) reports. Oceana in Virginia
Beach is NTU, Norfolk International is ORF. Only a station code and dates are sent.
"""
from __future__ import annotations

import io
import ssl
import urllib.parse
import urllib.request

import pandas as pd

URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
TRACE_IN = 0.001  # "T" in a report: some rain fell, too little to measure


def fetch(station: str, start: str, end: str, tz: str = "America/New_York") -> str:
    """Raw report CSV from start up to (not including) end, dates as YYYY-MM-DD, times in tz."""
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    q = [("station", station.upper()), *[("data", d) for d in ("tmpf", "sknt", "vsby", "p01i", "wxcodes")],
         ("year1", a.year), ("month1", a.month), ("day1", a.day), ("year2", b.year), ("month2", b.month),
         ("day2", b.day), ("tz", tz), ("format", "onlycomma"), ("missing", "M"), ("trace", "T"),
         ("report_type", 3), ("report_type", 4)]
    try:  # some Windows computers have an incomplete certificate list; certifi carries a full one
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    with urllib.request.urlopen(f"{URL}?{urllib.parse.urlencode(q)}", timeout=60, context=ctx) as r:
        text = r.read().decode("utf-8")
    if not text.startswith("station,"):
        raise RuntimeError(f"The weather service did not send data: {text[:120].strip()}")
    return text


def hourly(text: str) -> pd.DataFrame:
    """One row per clock hour: rain_in, trace, visibility_mi, temp_f, wind_mph, weather codes.

    Rain in a report is the running total since the last routine report, a few minutes before the hour.
    So the rain of an hour is the largest total between two routine reports, never their sum.
    """
    d = pd.read_csv(io.StringIO(text), na_values="M")
    d["ts"] = pd.to_datetime(d["valid"])
    if d.empty:
        raise ValueError("No weather reports for those dates")
    d["trace"] = d["p01i"].astype(str).eq("T")
    d["rain"] = pd.to_numeric(d["p01i"].replace("T", TRACE_IN), errors="coerce")
    routine = int(d["ts"].dt.minute.mode().iloc[0])
    lead = pd.Timedelta(minutes=59 - routine if routine >= 45 else -routine - 1)
    g = d.groupby((d["ts"] + lead).dt.floor("h"))
    out = g.agg(rain_in=("rain", "max"), trace=("trace", "any"), visibility_mi=("vsby", "min"),
                temp_f=("tmpf", "mean"), wind_mph=("sknt", "mean"),
                weather=("wxcodes", lambda x: " ".join(sorted(set(" ".join(x.dropna()).split())))))
    out["wind_mph"] *= 1.15078
    out = out.reindex(pd.date_range(out.index.min(), out.index.max(), freq="h"))  # gaps stay empty, never 0
    out.index.name = "hour_start"
    return out.round({"rain_in": 3, "temp_f": 1, "wind_mph": 1})
