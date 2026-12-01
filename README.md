# eulp-weather-events

Recomputes heating and cooling in NREL ResStock and ComStock hourly building load files for the days of an observed
weather event, keeping every other end use as in the base year.

The package takes the building files of a base year (2018: ResStock 2024 Release 2 and ComStock 2024 Release 1,
AMY2018) and a dated window of observed weather, and returns the same files with heating and cooling recomputed for
the event days from NOAA station temperatures. The totals that hold heating and cooling move by the same change;
every other column keeps its base-year values.

## Words

- Base year: the weather year of the building files the package starts from, here 2018 (ResStock 2024 Release 2 and
  ComStock 2024 Release 1, AMY2018).
- Event: a dated window of observed weather, for example 14 to 17 February 2021.
- Injection: recomputing a building's heating and cooling for the event days from the event temperatures, moving
  the totals that hold them by the same change and keeping every other column as in the base year.
- Rule E (homes): fit a time-of-week and temperature line on the heat (and cooling) the system delivers, turn
  delivered heat into electricity with NREL's equipment rules (heat pump capacity retention, backup at a coefficient
  of performance of 1, resistance at 1, fan and pump ratios), then add a random forest, pooled per heating class, that
  learns the residual inside the fitted temperature range only.
- Rule B (businesses, cooling and fans): a time-of-week and temperature line fitted on electricity per building,
  capped at the building's largest base-year value (Mathieu et al. 2011, https://doi.org/10.1109/TSG.2011.2145010).
- Rule D4 (businesses, heating): the random forest of Victor-Gallardo et al. 2025
  (https://doi.org/10.1109/EPEC65543.2025.11230441, code
  https://github.com/DeltaE/c-ml-demand-eulp/tree/63cb8c0116b9a6399e23ce9a42bc2b821af4281d) on the indoor-outdoor
  temperature difference with building features, pooled per heating class.
- Capacity retention: the share of its rated heating a heat pump still gives at a cold outdoor temperature.
- Gap: an hour of the event window for which a building's weather station reported no temperature.

## What the package does

- Homes: every weather series (heating and its parts, cooling and its parts) from rule E. Rule E's total is shared
  among the file columns (`heating`, `heating_hp_bkup`, `heating_hp_bkup_fa`, `heating_fans_pumps`; `cooling`,
  `cooling_fans_pumps`) in proportion to the parts of its first step at the same hour.
- Businesses: the heating series (`heating`) from rule D4; the cooling series (`cooling` + `heat_rejection`) and the
  fans and pumps series (`fans` + `pumps` + `heat_recovery`) from rule B, shared among their columns in proportion to
  the base-year values of the same hour.
- Temperature: homes use the mean of the same hour and the two hours before; businesses use the same hour. In the base
  year homes read the in-file outdoor temperature and businesses their county weather file (row labelled H minus 1
  joined to the building hour labelled H). Event temperatures come from the NOAA station mapped to the building's
  county (`params/stations_map.csv`), UTC moved to EST by minus 5 hours.
- Heat pump capacity retention (`params/retention.csv`): 2024 upgrades 1 and 4, r(T) = 0.4930 + 0.004914 T (T in
  deg F, three-hour mean), floored at 0 and capped at 1; 2024 upgrade 2, 0.90 at 5 deg F on a straight line to 1.0 at
  47 deg F; heat pumps already in the base-year files, 0.50 at 5 deg F to 1.0 at 47 deg F (ASSUMPTION).
- No event-day load enters any fit: every fit asserts that its hours lie in the base year and on none of the excluded
  days, and raises `LeakError` otherwise.

Totals in the building files: on every row of the event hours, the sum of the changes of the part columns (new
value minus base-year value) is added to each total that holds the parts, and to its `_intensity` twin through the same
file factor the parts use. Homes: `out.electricity.total.energy_consumption`, `out.electricity.net.energy_consumption`,
`out.site_energy.total.energy_consumption` and `out.site_energy.net.energy_consumption`. Businesses:
`out.electricity.total.energy_consumption` and `out.site_energy.total.energy_consumption`. In ResStock 2024 Release 2
and ComStock 2024 Release 1 each of these is, row by row, a sum that includes every electricity end use, in kWh like the
parts (net columns add the parts before PV is taken off). Rows outside the event hours, and files with none of these
columns, keep their totals. The fuel totals (natural gas, propane, fuel oil, district heating, district cooling, other
fuel) do not move, because the package replaces electricity columns only. The ResStock emissions columns
`out.total.<scenario>.co2e_kg` and `out.total.<scenario>__<fuel>.co2e_kg` do not move either: they are in kg of CO2e
and depend on hourly emission factors that the files do not carry.

Pooled pieces: the forests of rules D4 and E are trained on all buildings of one heating class passed in one call. A
call with few buildings trains a weaker forest, so pass a whole building set at once.

Every number the rules use lives in a table under `src/eulp_weather_events/params/` (columns `name, value, unit,
source_or_assumption`), with an external source or a line labelled ASSUMPTION. The code holds no such number.

## Settings

```yaml
weather_injection:
  event: february_2021          # a name from params/events.csv, or none
  window: null                  # or {start: YYYY-MM-DD, end: YYYY-MM-DD} to use any other window
  placement: same_dates
  temperature_source: noaa_stations
  gap_fill: interpolate_then_nearest   # default; or none
```

- Named events: `february_2021` (14 to 17 February 2021), `december_2022` (22 to 24 December 2022), `august_2023`
  (1 to 31 August 2023), `ercot_cold_1989` (24 to 26 December 1989) and `ercot_heat_2012` (25 to 27 June 2012). The
  last two are NERC's ERCOT benchmark dates 25 December 1989 and 26 June 2012 with the day before and the day after.
- `event: none` with no window returns every file unchanged, byte for byte. `event: none` with a window uses that
  window. A named event together with a window is refused.
- Placement `same_dates` (ASSUMPTION): the event's temperatures are placed on the same month and day of the base year
  (14 to 17 February 2021 replaces 14 to 17 February 2018), so the non-weather end uses and the hour-of-week terms come
  from the base-year days they replace. The base-year days keep their own weekdays and holidays. A 29 February in an
  event window has no day in 2018 and is dropped, with a warning.
- `gap_fill: interpolate_then_nearest` is the default (`params/temperature.csv` row `gap_fill_default`): gaps up to 2
  hours by straight line; longer gaps from the nearest station that reports in that hour, shifted by the mean
  difference between the two stations at the same hour of day over the 30 days before the window. The result counts
  interpolated and neighbour hours, with each neighbour and its offset. `gap_fill: none` (or null or false): a
  building-hour without a station temperature keeps its base-year heating and cooling, and the result counts those
  building-hours. With none an event peak is understated whenever stations are silent in its coldest or hottest hours.
  `validation/blind_fill.py` hides station hours that were reported, fills them with this rule and compares.
- A building whose station has no record in the event year takes the nearest station with a record for the whole
  window.

## Install

```
pip install -e ".[test]"
pytest
```

Python 3.11 or later. Dependencies: numpy, pandas, scikit-learn, pyarrow, pyyaml.

## Worked example

```python
import pandas as pd
from eulp_weather_events import load, inject_folder

settings = load("settings.yaml")              # the weather_injection block above
base = pd.read_csv("TX_baseline_metadata_and_annual_results.csv").set_index("bldg_id")
up1 = pd.read_parquet("TX_upgrade01_metadata_and_annual_results.parquet")

report = inject_folder(
    in_dir="buildings_2018",                  # <bldg_id>-<upgrade>.parquet, 15-minute ResStock files
    out_dir="buildings_february_2021",
    sector="res",
    settings=settings,
    base_meta=base,
    noaa_dirs=["noaa"],                       # NOAA Global Hourly files as noaa/<year>/<USAF><WBAN>.csv
    upgrade_of=1,
    upgrade_meta={1: up1},
)
print(report.gap_counts)                      # building-hours kept at base-year values, filled hours, stand-ins
```

Businesses take `sector="com"` and `county_weather_dir`, the folder of NREL county weather files
`<county>_2018.csv`. For arrays already in memory, `inject_hourly` (one setting) and `inject_many` (several settings,
one fit) return the new hourly values of every part column on the event hours; they return parts only, and
`inject_building` moves the totals when it writes a file.

NOAA files: https://www.ncei.noaa.gov/data/global-hourly/access/<year>/<USAF><WBAN>.csv (the address forwards to
NOAA's copy at https://noaa-global-hourly-pds.s3.amazonaws.com/<year>/<USAF><WBAN>.csv).

## Known limits

- Homes need ResStock 2024 Release 2 columns (delivered loads in kBtu); businesses need ComStock 2024 Release 1
  columns. Other releases are not checked.
- For `ercot_cold_1989`, 35 of the 77 stations of the map have a 1989 file in NOAA Global Hourly, so most buildings
  take a stand-in station.

## Sources

- NREL End-Use Load Profiles, ResStock 2024 Release 2 and ComStock 2024 Release 1:
  https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2024/
- ResStock 2024 Release 2 documentation (heat pump capacity retention, pp. 8 to 13):
  https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2024/resstock_tmy3_release_2/resstock_documentation_2024_release_2.pdf
- Mathieu, Price, Kiliccote and Piette 2011: https://doi.org/10.1109/TSG.2011.2145010
- Victor-Gallardo et al. 2025: https://doi.org/10.1109/EPEC65543.2025.11230441
- NOAA Global Hourly (Integrated Surface Data): https://www.ncei.noaa.gov/data/global-hourly/access/
- NERC TPL-008-1 benchmark weather events (ERCOT dates, pp. 8 and 10):
  https://www.nerc.com/globalassets/standards/projects/2023-07/tpl-008-1-ero-benchmark-weather-event-development-and-maintenance-process-final.pdf
- Every other value: the `source_or_assumption` column of the tables in `src/eulp_weather_events/params/`.

## License

License: Apache 2.0, see [LICENSE](LICENSE).
