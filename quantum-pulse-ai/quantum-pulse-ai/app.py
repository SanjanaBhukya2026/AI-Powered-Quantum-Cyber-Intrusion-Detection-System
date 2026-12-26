"""
app.py
======

Quantum-Pulse AI :: Module 3 -- Streamlit Command Center
--------------------------------------------------------------------------

This module is the operator-facing dashboard for the Quantum-Pulse AI
Software-Defined Security Architecture. It ties together:

    * Module 1 (``pqc_crypto.py``)  -- hybrid ML-KEM-768 / AES-256-GCM
      encryption engine and the ``KeyBufferPool`` ephemeral key cache.
    * Module 2 (``ai_engine.py``)   -- Stacked LSTM behavioral anomaly
      detector and ``AnomalyDecisionEngine``.

into a single dark-themed, real-time "Command Center" that:

    1. Streams simulated (or, given elevated privileges, real) network
       telemetry through the AI engine's rolling-window classifier.
    2. Surfaces live security-posture metrics and a color-reactive
       Plotly telemetry chart.
    3. Lets an operator inject a simulated wiretap/jitter anomaly from
       the sidebar to exercise the detection and response pipeline.
    4. Autonomously performs a sub-5ms ML-KEM-768 key re-handshake
       (drawn from Module 1's pre-warmed ``KeyBufferPool``) whenever the
       intrusion probability crosses the 0.85 threshold, and records a
       structured, timestamped entry in an in-memory audit log.
    5. Lets the operator export the full cryptographic/threat audit
       trail as a structured JSON SIEM log.

Run with:
    streamlit run app.py

Author:  Quantum-Pulse AI Security Engineering
Module:  3 of N (app.py)
Python:  3.12+
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from collections import deque
from datetime import datetime, timezone
from typing import Deque, Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------
# Module 1 / Module 2 imports
# --------------------------------------------------------------------------
try:
    import pqc_crypto

    _PQC_IMPORT_ERROR: Optional[BaseException] = None
except ImportError as exc:  # pragma: no cover
    pqc_crypto = None  # type: ignore[assignment]
    _PQC_IMPORT_ERROR = exc

try:
    import ai_engine

    _AI_IMPORT_ERROR: Optional[BaseException] = None
except ImportError as exc:  # pragma: no cover
    ai_engine = None  # type: ignore[assignment]
    _AI_IMPORT_ERROR = exc


# --------------------------------------------------------------------------
# Logging configuration
# --------------------------------------------------------------------------
logger = logging.getLogger("quantum_pulse_ai.app")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
APP_TITLE: str = "Quantum-Pulse AI // Command Center"
INTRUSION_THRESHOLD: float = 0.85
TICK_INTERVAL_SECONDS: float = 1.0
CHART_HISTORY_LENGTH: int = 60
KEY_REHANDSHAKE_COOLDOWN_SECONDS: float = 3.0
AUDIT_LOG_MAX_ENTRIES: int = 500
KEY_BUFFER_POOL_SIZE: int = 8
SYNTHETIC_TRAIN_SAMPLES: int = 1500
SYNTHETIC_TRAIN_EPOCHS: int = 4

COLOR_BRIGHT_RED: str = "#FF1744"
COLOR_BRIGHT_GREEN: str = "#00E676"
COLOR_BG_PRIMARY: str = "#0B0E14"
COLOR_BG_PANEL: str = "#121722"
COLOR_ACCENT_CYAN: str = "#00E5FF"
COLOR_TEXT_MUTED: str = "#8B98A9"


# ==========================================================================
# Cached (process-lifetime) resource construction
# ==========================================================================
@st.cache_resource(show_spinner="Training Stacked LSTM anomaly-detection model...")
def _load_decision_engine() -> "ai_engine.AnomalyDecisionEngine":
    """
    Build, train, and return a singleton ``AnomalyDecisionEngine``
    backed by a freshly trained Stacked LSTM model.

    Cached via ``st.cache_resource`` so training happens exactly once
    per running Streamlit process, regardless of how many browser
    sessions connect or how many script reruns occur.

    Returns:
        A ready-to-use ``AnomalyDecisionEngine`` instance.
    """
    features, labels = ai_engine.generate_synthetic_training_data(
        num_samples=SYNTHETIC_TRAIN_SAMPLES, anomaly_fraction=0.3
    )

    # Critical: the streaming ThreadSafeWindowScaler used at inference time
    # standardizes every sequence before it reaches the model. The model
    # must therefore be TRAINED on data standardized the same way, or the
    # learned decision boundary will not transfer to live telemetry. We
    # warm the streaming scaler on the raw training distribution first,
    # then normalize the training set through that exact scaler.
    flat_rows = features.reshape(-1, ai_engine.FEATURE_COUNT)
    streaming_scaler = ai_engine.ThreadSafeWindowScaler(
        history_size=len(flat_rows), refit_interval=len(flat_rows)
    )
    for row in flat_rows:
        streaming_scaler.add_observation(float(row[0]), float(row[1]), float(row[2]))

    normalized_features = np.stack(
        [streaming_scaler.transform(sequence) for sequence in features], axis=0
    )

    model = ai_engine.build_lstm_model()
    model.fit(
        normalized_features,
        labels,
        epochs=SYNTHETIC_TRAIN_EPOCHS,
        batch_size=64,
        verbose=0,
    )

    engine = ai_engine.AnomalyDecisionEngine(
        model=model,
        scaler=streaming_scaler,
        intrusion_threshold=INTRUSION_THRESHOLD,
    )
    logger.info("AnomalyDecisionEngine trained and cached for dashboard use.")
    return engine


@st.cache_resource(show_spinner="Warming Post-Quantum ephemeral key buffer pool...")
def _load_key_buffer_pool() -> "pqc_crypto.KeyBufferPool":
    """
    Construct and start a singleton ``KeyBufferPool`` so pre-computed
    ML-KEM-768 keypairs are ready for near-instant retrieval by the
    autonomous re-handshake loop.

    Returns:
        A started ``KeyBufferPool`` instance.
    """
    pool = pqc_crypto.KeyBufferPool(
        pool_size=KEY_BUFFER_POOL_SIZE, replenish_interval_seconds=0.05
    )
    pool.start()
    time.sleep(0.3)  # allow the background worker to pre-fill the buffer
    logger.info("KeyBufferPool started and cached for dashboard use.")
    return pool


@st.cache_resource
def _load_sequence_buffer() -> "ai_engine.RollingSequenceBuffer":
    """
    Construct a singleton ``RollingSequenceBuffer`` representing the
    monitored network's live 10-step telemetry window.

    Returns:
        A fresh ``RollingSequenceBuffer`` instance.
    """
    return ai_engine.RollingSequenceBuffer()


# ==========================================================================
# Session-state management
# ==========================================================================
def _derive_key_display_id(public_key: bytes) -> str:
    """
    Derive a short, human-readable, non-sensitive identifier for a PQC
    public key, suitable for on-screen display and audit-log entries.

    Args:
        public_key: The raw public key bytes.

    Returns:
        A 16-character uppercase hexadecimal identifier.
    """
    return hashlib.sha256(public_key).hexdigest()[:16].upper()


def _set_active_key(keypair: "pqc_crypto.PQCKeyPair") -> None:
    """
    Store ``keypair`` as the session's currently active PQC key,
    updating all derived display fields.

    Args:
        keypair: The ``PQCKeyPair`` to make active.
    """
    st.session_state.active_key = {
        "key_id": _derive_key_display_id(keypair.public_key),
        "algorithm": "ML-KEM-768" if keypair.is_post_quantum else "Fallback (X25519-ECDH)",
        "is_post_quantum": keypair.is_post_quantum,
        "public_key": keypair.public_key,
        "secret_key": keypair.secret_key,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _append_audit_entry(
    event_type: str,
    threat_confidence: float,
    latency_ms: Optional[float],
    extra: Optional[Dict[str, object]] = None,
) -> None:
    """
    Prepend a structured, timestamped record to the in-memory audit
    log (most recent event first), capped at ``AUDIT_LOG_MAX_ENTRIES``.

    Args:
        event_type: A short machine-readable event category, e.g.
            ``"AUTONOMOUS_KEY_REHANDSHAKE"``.
        threat_confidence: The intrusion probability associated with
            this event, in ``[0, 1]``.
        latency_ms: Measured operation latency in milliseconds, if
            applicable, else ``None``.
        extra: Additional structured fields to merge into the record.
    """
    entry: Dict[str, object] = {
        "timestamp_iso": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "threat_confidence": round(float(threat_confidence), 6),
        "active_key_id": st.session_state.active_key["key_id"],
        "kem_algorithm": st.session_state.active_key["algorithm"],
        "latency_ms": round(float(latency_ms), 4) if latency_ms is not None else None,
    }
    if extra:
        entry.update(extra)

    st.session_state.audit_log.insert(0, entry)
    if len(st.session_state.audit_log) > AUDIT_LOG_MAX_ENTRIES:
        del st.session_state.audit_log[AUDIT_LOG_MAX_ENTRIES:]


def _init_session_state(pool: "pqc_crypto.KeyBufferPool") -> None:
    """
    Initialize all per-session Streamlit state on first run. Idempotent
    across reruns: subsequent calls are no-ops.

    Args:
        pool: The active ``KeyBufferPool``, used to provision the
            session's initial PQC keypair.
    """
    if st.session_state.get("initialized", False):
        return

    st.session_state.initialized = True
    st.session_state.tick_count = 0
    st.session_state.telemetry_history: Deque[Dict[str, float]] = deque(
        maxlen=CHART_HISTORY_LENGTH
    )
    st.session_state.audit_log: List[Dict[str, object]] = []
    st.session_state.last_probability = 0.0
    st.session_state.last_latency_ms: Optional[float] = None
    st.session_state.last_rehandshake_time = 0.0
    st.session_state.running_mean_iat: Optional[float] = None
    st.session_state.intrusion_alert_active = False
    st.session_state.last_error: Optional[str] = None

    initial_keypair = pool.get_keypair()
    _set_active_key(initial_keypair)
    _append_audit_entry(
        event_type="INITIAL_KEY_PROVISION",
        threat_confidence=0.0,
        latency_ms=0.0,
        extra={"note": "Initial PQC keypair provisioned at session start."},
    )
    logger.info("Session state initialized for new dashboard session.")


# ==========================================================================
# Telemetry generation & tick processing
# ==========================================================================
def _generate_telemetry_event(inject_anomaly: bool) -> "ai_engine.TelemetryEvent":
    """
    Produce one simulated ``TelemetryEvent``, drawing from a benign or
    anomalous statistical profile depending on the sidebar toggle.

    IAT and jitter are computed against a session-local exponential
    running mean, mirroring the methodology used by Module 2's own
    telemetry sniffer fallback loop.

    Args:
        inject_anomaly: If True, generate a high-jitter, compressed-IAT,
            oversized-packet burst characteristic of a physical wiretap
            / traffic-injection anomaly. If False, generate steady-state
            benign traffic.

    Returns:
        A populated ``TelemetryEvent``.
    """
    now = time.time()

    if st.session_state.running_mean_iat is None:
        st.session_state.running_mean_iat = ai_engine.SIMULATED_BASE_IAT_SECONDS

    if inject_anomaly:
        iat = max(random.gauss(0.002, 0.0015), 1e-4)
        packet_size = min(max(random.gauss(1350.0, 100.0), 64.0), 1500.0)
    else:
        iat = max(
            random.gauss(ai_engine.SIMULATED_BASE_IAT_SECONDS, 0.004), 1e-4
        )
        packet_size = min(max(random.gauss(512.0, 150.0), 64.0), 1500.0)

    alpha = 0.2
    st.session_state.running_mean_iat = (
        alpha * iat + (1.0 - alpha) * st.session_state.running_mean_iat
    )
    jitter = abs(iat - st.session_state.running_mean_iat)
    if inject_anomaly:
        jitter = max(jitter, abs(random.gauss(0.02, 0.01)))

    return ai_engine.TelemetryEvent(
        timestamp=now,
        iat=iat,
        jitter=jitter,
        packet_size=packet_size,
        is_simulated=True,
    )


def _attempt_autonomous_rehandshake(
    pool: "pqc_crypto.KeyBufferPool", probability: float
) -> None:
    """
    If the key re-handshake cooldown has elapsed, pull a fresh keypair
    from the buffer pool, measure retrieval latency, activate it, and
    record a structured audit entry. If the cooldown is still active,
    record a lightweight "detection suppressed" audit entry instead so
    the audit trail still reflects sustained anomalous activity.

    Args:
        pool: The active ``KeyBufferPool``.
        probability: The intrusion probability that triggered this
            evaluation.
    """
    now = time.time()
    elapsed_since_last = now - st.session_state.last_rehandshake_time

    if elapsed_since_last < KEY_REHANDSHAKE_COOLDOWN_SECONDS:
        _append_audit_entry(
            event_type="ANOMALY_DETECTED_COOLDOWN_ACTIVE",
            threat_confidence=probability,
            latency_ms=None,
            extra={
                "note": "Re-handshake suppressed: cooldown window active.",
                "cooldown_remaining_seconds": round(
                    KEY_REHANDSHAKE_COOLDOWN_SECONDS - elapsed_since_last, 3
                ),
            },
        )
        return

    try:
        start_time = time.perf_counter()
        fresh_keypair = pool.get_keypair()
        latency_ms = (time.perf_counter() - start_time) * 1000.0
    except pqc_crypto.PQCCryptoError as exc:
        logger.exception("Autonomous key re-handshake failed.")
        st.session_state.last_error = f"Key re-handshake failed: {exc}"
        _append_audit_entry(
            event_type="KEY_REHANDSHAKE_FAILURE",
            threat_confidence=probability,
            latency_ms=None,
            extra={"error": str(exc)},
        )
        return

    previous_key_id = st.session_state.active_key["key_id"]
    _set_active_key(fresh_keypair)
    st.session_state.last_latency_ms = latency_ms
    st.session_state.last_rehandshake_time = now

    _append_audit_entry(
        event_type="AUTONOMOUS_KEY_REHANDSHAKE",
        threat_confidence=probability,
        latency_ms=latency_ms,
        extra={
            "trigger_reason": "intrusion_probability_exceeded_threshold",
            "threshold": INTRUSION_THRESHOLD,
            "previous_key_id": previous_key_id,
            "new_key_id": st.session_state.active_key["key_id"],
            "revoke_keys": True,
        },
    )
    logger.warning(
        "Autonomous key re-handshake executed: confidence=%.4f latency_ms=%.4f "
        "new_key_id=%s",
        probability,
        latency_ms,
        st.session_state.active_key["key_id"],
    )


def _process_tick(
    engine: "ai_engine.AnomalyDecisionEngine",
    seq_buffer: "ai_engine.RollingSequenceBuffer",
    pool: "pqc_crypto.KeyBufferPool",
    inject_anomaly: bool,
) -> None:
    """
    Advance the simulated network by one telemetry tick: generate an
    event, feed it through normalization + the rolling buffer, run
    inference once the buffer is full, update chart history, and drive
    the autonomous key re-handshake loop if an intrusion is detected.

    Args:
        engine: The shared ``AnomalyDecisionEngine``.
        seq_buffer: The shared ``RollingSequenceBuffer``.
        pool: The shared ``KeyBufferPool``.
        inject_anomaly: Current state of the sidebar anomaly-injection
            toggle.
    """
    event = _generate_telemetry_event(inject_anomaly)
    engine.scaler.add_observation(event.iat, event.jitter, event.packet_size)
    seq_buffer.push(event)

    probability = st.session_state.last_probability
    if seq_buffer.is_ready():
        try:
            raw_sequence = seq_buffer.snapshot_raw_array()
            probability = engine.predict_intrusion_probability(raw_sequence)
        except ai_engine.AIEngineError as exc:
            logger.exception("Inference failed during tick processing.")
            st.session_state.last_error = f"Inference error: {exc}"

    st.session_state.last_probability = probability
    st.session_state.telemetry_history.append(
        {
            "tick": st.session_state.tick_count,
            "iat_ms": event.iat * 1000.0,
            "jitter_ms": event.jitter * 1000.0,
            "probability": probability,
        }
    )

    if probability > INTRUSION_THRESHOLD:
        st.session_state.intrusion_alert_active = True
        _attempt_autonomous_rehandshake(pool, probability)
    else:
        st.session_state.intrusion_alert_active = False

    st.session_state.tick_count += 1


# ==========================================================================
# UI rendering
# ==========================================================================
def _inject_custom_css() -> None:
    """Inject a sleek, dark, quantum-security-themed CSS override."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: radial-gradient(circle at top left, #101826 0%, {COLOR_BG_PRIMARY} 55%);
            color: #E6EDF3;
            font-family: 'JetBrains Mono', 'Consolas', monospace;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {COLOR_BG_PANEL};
            border-right: 1px solid #1F2733;
        }}
        div[data-testid="stMetric"] {{
            background-color: {COLOR_BG_PANEL};
            border: 1px solid #1F2733;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 0 18px rgba(0, 229, 255, 0.05);
        }}
        div[data-testid="stMetricLabel"] {{
            color: {COLOR_TEXT_MUTED};
            letter-spacing: 0.03em;
            text-transform: uppercase;
            font-size: 0.75rem;
        }}
        h1, h2, h3 {{
            letter-spacing: 0.02em;
        }}
        .qpai-title-glow {{
            color: {COLOR_ACCENT_CYAN};
            text-shadow: 0 0 14px rgba(0, 229, 255, 0.45);
        }}
        .qpai-alert-banner {{
            background: linear-gradient(90deg, #3D0000 0%, #5A0000 100%);
            border: 1px solid {COLOR_BRIGHT_RED};
            box-shadow: 0 0 22px rgba(255, 23, 68, 0.35);
            color: #FFD7DC;
            padding: 14px 18px;
            border-radius: 10px;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-bottom: 14px;
        }}
        .qpai-nominal-banner {{
            background: linear-gradient(90deg, #002A16 0%, #003D20 100%);
            border: 1px solid {COLOR_BRIGHT_GREEN};
            box-shadow: 0 0 16px rgba(0, 230, 118, 0.25);
            color: #C9FFE3;
            padding: 10px 18px;
            border-radius: 10px;
            font-weight: 500;
            margin-bottom: 14px;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid #1F2733;
            border-radius: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    """Render the dashboard title and subtitle."""
    st.markdown(
        f"<h1 class='qpai-title-glow'>🛡️ {APP_TITLE}</h1>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Hybrid Post-Quantum Encryption (ML-KEM-768 + AES-256-GCM) · "
        "Stacked LSTM Behavioral Anomaly Detection · Autonomous Key Re-Handshake"
    )


def _render_alert_banner() -> None:
    """Render a color-coded status banner reflecting current security posture."""
    if st.session_state.intrusion_alert_active:
        st.markdown(
            "<div class='qpai-alert-banner'>"
            "⚠️ INTRUSION DETECTED — Autonomous ML-KEM-768 Key Re-Handshake "
            "Executed. Compromised key material has been revoked and rotated."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='qpai-nominal-banner'>"
            "✅ All systems nominal. Network telemetry within expected "
            "behavioral bounds."
            "</div>",
            unsafe_allow_html=True,
        )

    if st.session_state.last_error:
        st.warning(f"Last engine error: {st.session_state.last_error}")


def _render_metrics() -> None:
    """Render the four core live security-posture metrics."""
    probability = st.session_state.last_probability
    posture = "CRITICAL" if probability > INTRUSION_THRESHOLD else "OPTIMAL"
    posture_delta = "🔴 ANOMALOUS" if posture == "CRITICAL" else "🟢 NOMINAL"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label="Network Security Posture",
            value=posture,
            delta=posture_delta,
            delta_color="inverse" if posture == "CRITICAL" else "normal",
        )
    with col2:
        st.metric(
            label="Intrusion Probability (%)",
            value=f"{probability * 100:.2f}%",
        )
    with col3:
        active_key = st.session_state.active_key
        st.metric(
            label="Active PQC Key ID",
            value=active_key["key_id"],
            delta=active_key["algorithm"],
            delta_color="off",
        )
    with col4:
        latency = st.session_state.last_latency_ms
        st.metric(
            label="Key Re-handshake Latency (ms)",
            value=f"{latency:.3f} ms" if latency is not None else "N/A",
            delta="< 5ms target" if latency is not None and latency < 5.0 else None,
            delta_color="normal",
        )


def _render_telemetry_chart() -> None:
    """Render the real-time Plotly IAT / jitter chart with reactive coloring."""
    history = list(st.session_state.telemetry_history)
    if not history:
        st.info("Awaiting telemetry stream...")
        return

    ticks = [point["tick"] for point in history]
    iat_ms = [point["iat_ms"] for point in history]
    jitter_ms = [point["jitter_ms"] for point in history]
    latest_probability = history[-1]["probability"]

    trace_color = (
        COLOR_BRIGHT_RED if latest_probability > INTRUSION_THRESHOLD else COLOR_BRIGHT_GREEN
    )

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=ticks,
            y=iat_ms,
            mode="lines+markers",
            name="Inter-Arrival Time (ms)",
            line=dict(color=trace_color, width=2.5),
            marker=dict(color=trace_color, size=7, symbol="circle"),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=ticks,
            y=jitter_ms,
            mode="lines+markers",
            name="Jitter (ms)",
            line=dict(color=trace_color, width=2, dash="dot"),
            marker=dict(color=trace_color, size=7, symbol="diamond"),
        )
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLOR_BG_PRIMARY,
        plot_bgcolor=COLOR_BG_PANEL,
        height=420,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Telemetry Tick",
        yaxis_title="Milliseconds",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(family="JetBrains Mono, Consolas, monospace", color="#E6EDF3"),
    )
    figure.update_xaxes(gridcolor="#1F2733", zerolinecolor="#1F2733")
    figure.update_yaxes(gridcolor="#1F2733", zerolinecolor="#1F2733")

    st.plotly_chart(figure, width="stretch", key=f"telemetry_chart_{st.session_state.tick_count}")


def _render_audit_log() -> None:
    """Render a scrollable table view of the in-memory audit log."""
    audit_log = st.session_state.audit_log
    if not audit_log:
        st.info("No audit events recorded yet.")
        return
    st.dataframe(audit_log, width="stretch", height=320, hide_index=True)


def _render_sidebar(pool: "pqc_crypto.KeyBufferPool") -> bool:
    """
    Render the sidebar: anomaly-injection control and SIEM export tools.

    Args:
        pool: The active ``KeyBufferPool``, used to surface live
            buffer-pool telemetry to the operator.

    Returns:
        The current boolean state of the "Inject Physical Wiretap /
        Jitter Anomaly" toggle.
    """
    st.sidebar.header("⚔️ Threat Simulation Controls")
    inject_anomaly = st.sidebar.toggle(
        "Inject Physical Wiretap / Jitter Anomaly",
        value=False,
        key="inject_anomaly_toggle",
        help=(
            "When enabled, synthetic high-jitter, compressed-IAT, "
            "oversized-packet telemetry (characteristic of a physical "
            "wiretap or traffic-injection attack) is fed into the "
            "Stacked LSTM anomaly detector."
        ),
    )

    st.sidebar.divider()
    st.sidebar.header("🗂️ SIEM Audit Export")

    audit_log = st.session_state.audit_log
    audit_json = json.dumps(
        {
            "export_generated_at": datetime.now(timezone.utc).isoformat(),
            "system": "Quantum-Pulse AI",
            "module": "app.py",
            "event_count": len(audit_log),
            "events": audit_log,
        },
        indent=2,
        default=str,
    )

    st.sidebar.download_button(
        label="⬇️ Download SIEM JSON Log",
        data=audit_json,
        file_name=f"quantum_pulse_siem_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json",
        mime="application/json",
        width="stretch",
    )

    with st.sidebar.expander("🔎 View Raw SIEM JSON Stream"):
        if audit_log:
            st.json(audit_json)
        else:
            st.caption("No events recorded yet.")

    st.sidebar.divider()
    st.sidebar.header("🧬 Key Buffer Pool")
    pool_stats = pool.stats()
    st.sidebar.caption(
        f"Buffered keys: {pool_stats['current_buffered']}/{pool_stats['pool_size_target']}  \n"
        f"Total generated: {pool_stats['total_generated']}  \n"
        f"Total served: {pool_stats['total_served']}  \n"
        f"Synchronous fallbacks: {pool_stats['total_synchronous_fallbacks']}  \n"
        f"Algorithm: {pool_stats['algorithm']}  \n"
        f"Post-quantum: {'Yes' if pool_stats['is_post_quantum'] else 'No (fallback active)'}"
    )

    return inject_anomaly


# ==========================================================================
# Main entry point
# ==========================================================================
def main() -> None:
    """
    Configure and render the Quantum-Pulse AI Command Center dashboard,
    then drive a lightweight real-time refresh loop.
    """
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    if pqc_crypto is None or ai_engine is None:
        st.error(
            "Quantum-Pulse AI failed to import required modules.\n\n"
            f"pqc_crypto import error: {_PQC_IMPORT_ERROR}\n\n"
            f"ai_engine import error: {_AI_IMPORT_ERROR}\n\n"
            "Ensure pqc_crypto.py and ai_engine.py are present in the same "
            "directory as app.py before running `streamlit run app.py`."
        )
        st.stop()
        return

    try:
        engine = _load_decision_engine()
        pool = _load_key_buffer_pool()
        seq_buffer = _load_sequence_buffer()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Fatal error initializing Quantum-Pulse AI resources.")
        st.error(f"Fatal initialization error: {exc}")
        st.stop()
        return

    _init_session_state(pool)

    _render_header()
    inject_anomaly = _render_sidebar(pool)

    try:
        _process_tick(engine, seq_buffer, pool, inject_anomaly)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Tick processing failed.")
        st.session_state.last_error = f"Tick processing error: {exc}"

    _render_alert_banner()
    _render_metrics()

    st.divider()
    st.subheader("📡 Real-Time Network Telemetry")
    _render_telemetry_chart()

    st.divider()
    st.subheader("🧾 Cryptographic & Threat Audit Log")
    _render_audit_log()

    time.sleep(TICK_INTERVAL_SECONDS)
    st.rerun()


if __name__ == "__main__":
    main()
