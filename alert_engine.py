#!/usr/bin/env python3
"""
alert_engine.py
Evaluates MOS-corrected local forecasts and hardware QC diagnostics against
Tassajara operational thresholds, logging events to SQLite/PostgreSQL and
dispatching notifications via Webhook, SMTP Email, and Twilio SMS.
"""

import os
import json
import sqlite3
import smtplib
import logging
from email.message import EmailMessage
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any
import requests
import pandas as pd

logger = logging.getLogger("TassajaraAlerts")

# Notification Credentials (from environment)
WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")
TWILIO_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_FROM = os.getenv("TWILIO_FROM_NUMBER", "")
ALERT_SMS_TO = os.getenv("ALERT_SMS_TO_NUMBER", "")

# Operational Thresholds for Tassajara Canyon
FREEZE_THRESHOLD_C = -1.1        # 30.0 F hard-freeze pipe protection threshold
FIRE_RH_THRESHOLD_PCT = 18.0     # Critical low RH threshold
FIRE_WIND_GUST_MS = 11.2         # 25.0 mph canyon gust during low RH
HIGH_WIND_HAZARD_MS = 15.6       # 35.0 mph sycamore limb hazard in canyon
COOLDOWN_HOURS = 6               # Suppress duplicate alerts within 6 hours


class FacilityAlertManager:
    def __init__(self, db_path: str = "tassajara_weather.db"):
        self.db_path = db_path

    def _is_in_cooldown(self, alert_category: str) -> bool:
        """Checks if an alert of the same category was already dispatched within COOLDOWN_HOURS."""
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=COOLDOWN_HOURS)).isoformat()
        with sqlite3.connect(self.db_path, timeout=30) as conn:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT COUNT(*) FROM facility_alert_log
                WHERE alert_category = ? AND triggered_at_utc >= ?
                """,
                (alert_category, cutoff)
            )
            count = cur.fetchone()[0]
        return count > 0

    def _record_and_dispatch(
        self,
        valid_time_utc: str,
        category: str,
        severity: str,
        metric_val: float,
        threshold_val: float,
        message: str
    ) -> None:
        if self._is_in_cooldown(category):
            logger.info(f"Alert [{category}] suppressed by {COOLDOWN_HOURS}h cooldown hysteresis.")
            return

        channels = []
        # 1. Webhook Dispatch (Slack / Mattermost / Local Ops Channel)
        if WEBHOOK_URL:
            try:
                resp = requests.post(
                    WEBHOOK_URL,
                    json={"text": f"*[{severity} - {category}]* {message} (Valid: {valid_time_utc})"},
                    timeout=10
                )
                resp.raise_for_status()
                channels.append("WEBHOOK")
            except Exception as exc:
                logger.error(f"Webhook dispatch failed: {exc}")

        # 2. Twilio SMS Dispatch for CRITICAL alerts
        if severity == "CRITICAL" and TWILIO_SID and TWILIO_TOKEN and ALERT_SMS_TO:
            try:
                twilio_url = f"https://api.twilio.com/2010-04-01/Accounts/{TWILIO_SID}/Messages.json"
                resp = requests.post(
                    twilio_url,
                    auth=(TWILIO_SID, TWILIO_TOKEN),
                    data={"From": TWILIO_FROM, "To": ALERT_SMS_TO, "Body": f"TASSAJARA {category}: {message}"},
                    timeout=10
                )
                resp.raise_for_status()
                channels.append("TWILIO_SMS")
            except Exception as exc:
                logger.error(f"Twilio SMS dispatch failed: {exc}")

        # 3. Persist to Database Audit Log
        now_iso = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path, timeout=30) as conn:
            conn.execute(
                """
                INSERT INTO facility_alert_log (
                    triggered_at_utc, valid_time_utc, alert_category,
                    severity, metric_value, threshold_value, message, dispatched_channels
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now_iso, valid_time_utc, category, severity, metric_val, threshold_val, message, ",".join(channels))
            )
            conn.commit()
        logger.warning(f"Alert logged & dispatched [{category}]: {message}")

    @staticmethod
    def _num_col(df: pd.DataFrame, col: str, default: float) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(default)
        return pd.Series(default, index=df.index, dtype="float64")

    def evaluate_forecasts_and_hardware(
        self,
        mos_df: pd.DataFrame,
        diagnostics: Dict[str, Any],
        chews_obs: Dict[str, Any]
    ) -> None:
        """Evaluates the next 24 hours of future MOS-corrected forecasts and current hardware QC."""
        now_utc = datetime.now(timezone.utc)
        now_hr = now_utc.replace(minute=0, second=0, microsecond=0)

        if mos_df is not None and not mos_df.empty and "valid_time_utc" in mos_df.columns:
            fc = mos_df.copy()
            fc["_dt_utc"] = pd.to_datetime(fc["valid_time_utc"], utc=True, errors="coerce")
            next_24h = (
                fc.loc[fc["_dt_utc"].notna() & (fc["_dt_utc"] >= pd.Timestamp(now_hr))]
                .sort_values("_dt_utc", ascending=True)
                .drop_duplicates(subset=["_dt_utc"], keep="first")
                .head(24)
            )
        else:
            next_24h = pd.DataFrame()

        # 1. Hard Freeze Pipe Protection Check (using 10th percentile lower confidence bound)
        if not next_24h.empty and "corrected_temp_p10_c" in next_24h.columns:
            p10_s = pd.to_numeric(next_24h["corrected_temp_p10_c"], errors="coerce")
            freeze_mask = p10_s.notna() & (p10_s <= FREEZE_THRESHOLD_C)
            freeze_rows = next_24h.loc[freeze_mask]
            if len(freeze_rows) >= 2:
                first_hit = freeze_rows.iloc[0]
                min_p10_c = float(p10_s.loc[freeze_mask].min())
                min_p10_f = min_p10_c * 9.0 / 5.0 + 32.0
                raw_t_c = pd.to_numeric(first_hit.get("raw_nws_temp_c"), errors="coerce")
                raw_nws_txt = (
                    f"{float(raw_t_c) * 9.0 / 5.0 + 32.0:.1f}°F"
                    if pd.notna(raw_t_c)
                    else "N/A"
                )
                self._record_and_dispatch(
                    valid_time_utc=str(first_hit["valid_time_utc"]),
                    category="HARD_FREEZE",
                    severity="CRITICAL",
                    metric_val=round(min_p10_c, 2),
                    threshold_val=FREEZE_THRESHOLD_C,
                    message=(
                        f"Canyon cold-air pool freeze risk: MOS P10 forecast drops to {min_p10_f:.1f}°F "
                        f"({min_p10_c:.1f}°C) for {len(freeze_rows)} hrs (Raw NWS forecast: {raw_nws_txt}). "
                        f"Inspect and drain exposed bathhouse/cabin water lines."
                    )
                )

        # 2. Fire Weather / Ridge Wind Break-In Warning
        rh_s = self._num_col(next_24h, "corrected_rh_pct", 50.0) if not next_24h.empty else pd.Series(dtype="float64")
        gust_s = self._num_col(next_24h, "corrected_wind_gust_ms", 0.0) if not next_24h.empty else pd.Series(dtype="float64")
        fire_mask = (rh_s <= FIRE_RH_THRESHOLD_PCT) & (gust_s >= FIRE_WIND_GUST_MS) if not next_24h.empty else pd.Series(dtype=bool)
        fire_rows = next_24h.loc[fire_mask] if not next_24h.empty else pd.DataFrame()

        chews_obs = chews_obs or {}
        chews_gust_ms = float(chews_obs.get("wind_gust_ms") or 0.0)
        chews_rh = float(chews_obs.get("rh_pct") if chews_obs.get("rh_pct") is not None else 50.0)
        lapse = float(diagnostics.get("lapse_rate_chews_c_km") or 0.0)
        ridge_breakin = chews_gust_ms >= 17.8 and chews_rh <= FIRE_RH_THRESHOLD_PCT and lapse >= 7.5

        if not fire_rows.empty or ridge_breakin:
            if not fire_rows.empty:
                hit_idx = fire_rows.index[0]
                hit_rh = float(rh_s.loc[hit_idx])
                hit_gust_mph = float(gust_s.loc[hit_idx]) * 2.23694
                valid_t = str(fire_rows.iloc[0]["valid_time_utc"])
                metric_v = round(hit_rh, 1)
                detail = (
                    f"Forecast canyon gust {hit_gust_mph:.0f} mph at {hit_rh:.0f}% RH "
                    f"(Chews Ridge live: {chews_gust_ms*2.23694:.0f} mph, {chews_rh:.0f}% RH, lapse {lapse:.1f} C/km)."
                )
            else:
                valid_t = now_utc.isoformat()
                metric_v = round(chews_rh, 1)
                detail = (
                    f"Chews Ridge gusting {chews_gust_ms*2.23694:.0f} mph at {chews_rh:.0f}% RH "
                    f"with mixing lapse rate {lapse:.1f} C/km."
                )
            self._record_and_dispatch(
                valid_time_utc=valid_t,
                category="FIRE_WEATHER",
                severity="CRITICAL",
                metric_val=metric_v,
                threshold_val=FIRE_RH_THRESHOLD_PCT,
                message=(
                    f"Critical Fire Weather conditions detected/forecast in Tassajara Canyon. "
                    f"{detail} Initiate Tassajara fire-watch protocol."
                )
            )

        # 3. High Canyon Wind / Sycamore Canopy Hazard
        if not next_24h.empty:
            wind_mask = gust_s >= HIGH_WIND_HAZARD_MS
            if wind_mask.any():
                peak_idx = gust_s.loc[wind_mask].idxmax()
                peak_gust_ms = float(gust_s.loc[peak_idx])
                gust_mph = peak_gust_ms * 2.23694
                self._record_and_dispatch(
                    valid_time_utc=str(next_24h.loc[peak_idx, "valid_time_utc"]),
                    category="HIGH_WIND",
                    severity="WARNING",
                    metric_val=round(peak_gust_ms, 2),
                    threshold_val=HIGH_WIND_HAZARD_MS,
                    message=(
                        f"MOS forecast predicts canyon wind gusts up to {gust_mph:.1f} mph. "
                        f"Secure outdoor fixtures and exercise caution under sycamore canopy near Stone Office."
                    )
                )

        # 4. Automated Hardware Maintenance & Sensor QC Ticket
        qc_flag = str(diagnostics.get("qc_flag") or "OK")
        if qc_flag != "OK":
            notes_str = " | ".join(diagnostics.get("qc_notes", [])) or f"Active hardware QC flag: {qc_flag}"
            if qc_flag == "WARN_RADIATION_SHIELD_BIAS":
                qc_metric = float(
                    diagnostics.get("lapse_rate_chews_c_km")
                    if diagnostics.get("lapse_rate_chews_c_km") is not None
                    else (diagnostics.get("lapse_rate_ventana_c_km") or 0.0)
                )
                qc_thresh = 12.5
            elif qc_flag == "ERR_RAIN_GAUGE_CLOG":
                qc_metric = float(diagnostics.get("tass_rh_pct") or 0.0)
                qc_thresh = 88.0
            else:
                qc_metric = 0.0
                qc_thresh = 0.0
            self._record_and_dispatch(
                valid_time_utc=now_utc.isoformat(),
                category="HARDWARE_QC",
                severity="ADVISORY",
                metric_val=round(qc_metric, 2),
                threshold_val=qc_thresh,
                message=f"Automated Vantage Pro2 QC Trigger [{qc_flag}]: {notes_str}"
            )
def _ensure_alert_log_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS facility_alert_log (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
            triggered_at_utc TEXT NOT NULL,
            valid_time_utc TEXT NOT NULL,
            alert_category TEXT NOT NULL,
            severity TEXT NOT NULL,
            metric_value REAL,
            threshold_value REAL,
            message TEXT NOT NULL,
            dispatched_channels TEXT
        )
        """
    )


def evaluate_alerts(db_path: str = "tassajara_weather.db") -> None:
    """Pipeline entry point called hourly by run_hourly_mos_pipeline.py."""
    from ingest_weather import compute_microclimate_diagnostics

    with sqlite3.connect(db_path, timeout=30) as conn:
        _ensure_alert_log_schema(conn)
        obs_df = pd.read_sql_query(
            "SELECT * FROM local_observations WHERE temp_c IS NOT NULL ORDER BY valid_time_utc DESC LIMIT 1",
            conn,
        )
        anchor_ts = (
            str(obs_df.iloc[0]["valid_time_utc"])
            if not obs_df.empty
            else datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0).isoformat()
        )
        tass_obs = obs_df.iloc[0].to_dict() if not obs_df.empty else {}

        refs_df = pd.read_sql_query(
            """
            WITH ranked AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY station_id ORDER BY valid_time_utc DESC) AS rn
                FROM reference_observations
                WHERE COALESCE(source, '') NOT IN ('OPENMETEO_SYNTH', 'OFFLINE')
                  AND valid_time_utc >= strftime('%Y-%m-%dT%H:%M:%S+00:00', ?, '-6 hours')
            )
            SELECT * FROM ranked WHERE rn = 1
            """,
            conn,
            params=(anchor_ts,),
        )
        ref_obs: Dict[str, Dict[str, Any]] = {}
        for _, r in refs_df.iterrows():
            d = r.to_dict()
            d["online"] = True
            ref_obs[str(r["station_id"])] = d

        mos_df = pd.read_sql_query(
            """
            SELECT * FROM mos_corrected_forecasts
            WHERE issue_time_utc = COALESCE(
                (
                    SELECT issue_time_utc FROM mos_corrected_forecasts
                    WHERE model_version != 'MOS_GBM_v3_OOF'
                    GROUP BY issue_time_utc HAVING COUNT(*) >= 24
                    ORDER BY issue_time_utc DESC LIMIT 1
                ),
                (
                    SELECT issue_time_utc FROM mos_corrected_forecasts
                    WHERE model_version != 'MOS_GBM_v3_OOF'
                    ORDER BY issue_time_utc DESC LIMIT 1
                )
            )
              AND model_version != 'MOS_GBM_v3_OOF'
            ORDER BY valid_time_utc ASC
            """,
            conn,
        )

    diagnostics = compute_microclimate_diagnostics(tass_obs, ref_obs) if tass_obs else {"qc_flag": "OK", "qc_notes": []}
    diagnostics["tass_rh_pct"] = tass_obs.get("rh_pct")
    stored_qc = str(tass_obs.get("qc_flag") or "OK")
    if diagnostics.get("qc_flag", "OK") == "OK" and stored_qc != "OK":
        diagnostics["qc_flag"] = stored_qc

    chews_obs = ref_obs.get("CHWC1", {})
    FacilityAlertManager(db_path=db_path).evaluate_forecasts_and_hardware(mos_df, diagnostics, chews_obs)
