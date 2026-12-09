# Dataset Quality, Provenance & Known Anomalies (`tassajara-weather`)

This document is the formal data-quality and errata log for `tassajara_weather.db` (`MT-Wildhack/tassajara-weather`). It is intended for researchers, collaborators, and maintainers who want to reuse Stone Office weather observations without misinterpreting hardware configuration epochs, sensor quirks, or telemetry gaps.

---

## 1. Station & Dataset Scope

* **Primary Station:** Stone Office, Tassajara Zen Mountain Center — **Davis Vantage Pro2 Cabled Console** (Station ID `36966`, `36.2337°N, -121.5501°W`, `466 m` / `1,529 ft` MSL, `0.254 mm` / `0.01 in` tipping-bucket rain collector, `LARGE` 7905L wind cups, 15-minute console archive aggregated to hourly UTC rows in `local_observations`).
* **Archive Span Verified:** `2025-06-21T03:00:00+00:00` onward (`12` of the first `17` full calendar months are `100%` complete at `672–744` hourly rows/month).
* **Reference Network (`reference_observations`):** Five Santa Lucia boundary stations (`CHWC1`, `VTCC1`, `CAHC1`, `ASRC1`, `PPSC1`) tagged by `source` (`RAWS_SYNOPTIC`, `NWS_OBS`, `IEM_CA_DCP`, or fallback `OPENMETEO_SYNTH`).
* **Timestamps:** All database timestamps are stored in ISO-8601 UTC (`+00:00`); operational reporting converts to `America/Los_Angeles` (PST `UTC-8` / PDT `UTC-7`).

---

## 2. Hardware Configuration & Calibration Epochs (`local_observations`)

| Epoch (UTC) | Affected Variables | Cause / Hardware State | Remediation & Researcher Guidance |
| :--- | :--- | :--- | :--- |
| **`2025-06-21T03:00Z` – Early Dec 2026 (Bundle 5B Console Flip)** | Sea-level barometric pressure (`~15.5 hPa` / `~0.46–0.48 inHg` bias) | Console elevation was set to legacy `1,962 ft` instead of surveyed `1,529 ft` (`466 m`) MSL (with a brief test change to `1,590 ft` and immediate revert to `1,962 ft` during `2026-11-26` troubleshooting). | **Homogenized in DB** via `migrate_archive_202612.py` (Bundle 5B). Raw pre-flip WeatherLink cloud exports still carry the `1,962 ft` offset; `tassajara_weather.db` is already corrected. |
| **`2025-06-21T03:00Z` – Early Dec 2026 (Bundle 5B Console Flip)** | Wind speed, wind gust, wind direction | Console wind-cup setting (`SMALL` vs. physical `LARGE` 7905L cups) and legacy 16-point wind direction quantization prior to Bundle 5B. | **Scaled / homogenized in DB** via `migrate_archive_202612.py`. Treat wind-speed trend comparisons across the Dec 2026 boundary with caution. |
| **June – July 2025** | Timestamps / diurnal alignment | Early raw WeatherLink exports exhibited AM/PM timestamp lag flips and elevated July thermal residuals. | **Rebuilt** cleanly on `2026-12-03` via `rebuild_clean_vp2_archive.py` (`12,563` clean VP2 rows). Avoid mixing pre-rebuild CSV exports with the current SQLite archive. |
| **Pre-`2026-11-26` legacy console exports** | `precip_1hr_mm` quantum (`0.02 in` vs. `0.01 in`) | Prior console/export settings occasionally reflected `0.02 in` increments; collector was verified and locked at `0.01 in` (`0.254 mm`) with an Oct 1 rain season on `2026-11-26` and re-confirmed during the Dec 2026 console flip. | **Audited in DB**; check storm-total parity against `CHWC1` / `ASRC1` when analyzing pre-Nov 2026 heavy rain events. |
| **Early Nov 2026 live pipeline runs** | `precip_1hr_mm`, 3-hour MSLP tendency, forecast leads | Early pipeline versions could double-count rolling 60-min rainfall across `:05` hourly runs, used discrete console pressure-trend codes, and logged `lead_time_hours = 0` alongside causal leads. | **Fixed in pipeline.** Current ingestion enforces mass-conserving clock-hour rain deltas (`console_day_mm - prior_today_mm`), continuous 1-hour UTC MSLP differencing, and `lead_time_hours >= 1`. |
| **Ongoing (all epochs)** | `precip_1hr_mm` (`0.254 mm` / `0.01 in` tips) | Single `0.01 in` tipping-bucket clicks during near-freezing, high-RH (`>= 95%`) clear mornings (e.g., `2026-12-06T15:00Z` at `34.1°F`, `97% RH`) can result from frost or heavy dew melting in the collector. | **Preserved raw in DB** for 1:1 console parity. UI display suppresses isolated `0.01 in` clear-sky clicks; researchers analyzing light precipitation events should cross-check `rh_pct`, `temp_c`, and sky cover. |

---

## 3. Verified Hourly Data Gaps (`local_observations`)

Every interval with a gap greater than `1.5 hours` between consecutive `valid_time_utc` timestamps from `2025-06-21T03:00Z` through `2026-12-06T20:00Z` (`52` missing hours total across `17.5` months):

| Gap Start (Last Valid UTC) | Gap End (Next Valid UTC) | Missing Hours | Likely Cause / Context |
| :--- | :--- | :---: | :--- |
| `2025-11-02T08:00:00+00:00` | `2025-11-02T10:00:00+00:00` | **1 hr** (`09:00Z`) | US Pacific DST fallback (`02:00 PDT → 01:00 PST`) archive boundary skip. |
| `2026-01-20T23:00:00+00:00` | `2026-01-21T02:00:00+00:00` | **2 hrs** | Brief winter telemetry interruption. |
| `2026-03-27T08:00:00+00:00` | `2026-03-27T13:00:00+00:00` | **4 hrs** | Overnight telemetry interruption. |
| `2026-09-03T23:00:00+00:00` | `2026-09-04T02:00:00+00:00` | **2 hrs** | Brief early-September interruption *(note: August 2026 Timber Fire month is `744/744` complete)*. |
| `2026-11-01T10:00:00+00:00` | `2026-11-01T12:00:00+00:00` | **1 hr** (`11:00Z`) | US Pacific DST fallback morning skip. |
| `2026-11-26T23:00:00+00:00` | `2026-11-29T01:00:00+00:00` | **42 hrs** *(8 staggered gaps of 4–10 hrs)* | **Late-November WeatherLinkIP logger stall** (`2026-11` total: `677 / 720` hrs). Partial packets survived at `11-27 05Z/15Z/23Z` and `11-28 03Z/07Z/16Z/21Z`; remaining 42 hours are absent from `local_observations`. |

---

## 4. Reference Station & Forecast Caveats

* **`VTCC1` (Ventana Cone, 1,453 m):** Precipitation-only MPWMD ALERT gauge with no physical thermometer (`temp_c` is `NULL` by design).
* **`CHWC1` (Chews Ridge, 1,536 m):** Reports live temperature and tipping-bucket rain via `IEM_CA_DCP`, but intermittently omits temperature on rain-only ALERT bulletins.
* **Synthetic Fallbacks (`OPENMETEO_SYNTH`):** Whenever a live regional station feed fails or exceeds the 3-hour staleness threshold, `reference_observations` records an Open-Meteo fallback row marked `source = 'OPENMETEO_SYNTH'`. These rows are excluded from hydrological spillover and should be filtered out for observed-only studies.
* **Mid-November 2026 QPF Unit Bug (Repaired):** An early November 2026 NWS `/gridpoints/MTR` ingestion bug temporarily wrote 1000x-inflated QPF values before being repaired and purged on `2026-11-14`–`2026-11-16`.

---

## 5. Recommended Filtering Rules for Scientific Reuse

1. **Check timestamp continuity explicitly:** Never assume uniform 1-hour row spacing—compute `julianday(valid_time_utc)` differences and handle the `2026-11-26T23:00Z`–`2026-11-29T01:00Z` stall explicitly in rolling-window sums (e.g., 24h/72h rain or Water-Year-to-Date totals).
2. **Filter observed-only reference rows:** Use `WHERE source != 'OPENMETEO_SYNTH'` on `reference_observations` (and `local_observations`) for strictly physical measurements.
3. **Enforce causal forecast verification:** Join `nws_forecasts` / `mos_corrected_forecasts` to `local_observations` strictly on `issue_time_utc < valid_time_utc` and `lead_time_hours >= 1`, excluding `model_version = 'MOS_GBM_v3_OOF'` when auditing live operational skill.
4. **Re-audit gaps for newer releases:** Run the read-only SQLite gap query against `file:tassajara_weather.db?mode=ro` to append any newly observed outages before citing this dataset in external publications.
