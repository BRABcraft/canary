from canary.weather import hourly

HEAD = "station,valid,tmpf,sknt,vsby,p01i,wxcodes\n"


def test_running_totals_are_not_added_up():
    h = hourly(HEAD + "NTU,2026-12-05 04:56,64,10,10,0.00,M\nNTU,2026-12-05 05:16,64,10,2.5,0.07,+RA BR\n"
               "NTU,2026-12-05 05:35,64,10,4,0.14,-RA\nNTU,2026-12-05 05:56,64,10,9,0.15,-RA\n"
               "NTU,2026-12-05 06:56,64,10,9,T,M\n")
    assert h.loc["2026-12-05 05:00", "rain_in"] == 0.15
    assert h.loc["2026-12-05 05:00", "visibility_mi"] == 2.5
    assert h.loc["2026-12-05 06:00", "trace"] and h.loc["2026-12-05 06:00", "rain_in"] < 0.01
    assert h.loc["2026-12-05 04:00", "rain_in"] == 0


def test_late_report_counts_toward_next_hour_total_and_gaps_stay_empty():
    h = hourly(HEAD + "NTU,2026-12-05 00:56,60,5,10,0.00,M\nNTU,2026-12-05 01:56,60,5,10,0.02,-RA\n"
               "NTU,2026-12-05 03:56,60,5,10,0.00,M\n")
    assert list(h["rain_in"].isna()) == [False, False, True, False]
