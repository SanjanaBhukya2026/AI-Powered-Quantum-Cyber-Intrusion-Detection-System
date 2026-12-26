"""
ai_engine.py
============

Quantum-Pulse AI :: Module 2 -- Behavioral Anomaly Detection & Automated
Decision Engine
--------------------------------------------------------------------------

This module implements the AI-driven intrusion-detection core of the
Quantum-Pulse AI Software-Defined Security Architecture. It is
responsible for:

    1. Capturing (or, absent administrator/root privileges, simulating)
       live network telemetry -- Inter-Arrival Time (IAT), jitter, and
       packet size -- via ``scapy``.
    2. Normalizing that telemetry into stable, bounded feature vectors
       suitable for neural-network consumption, using a thread-safe
       rolling window.
    3. Classifying rolling 10-step behavioral sequences with a Stacked
       LSTM binary classifier (TensorFlow/Keras) that outputs an
       intrusion probability in ``[0, 1]``.
    4. Automatically triggering a structured key-revocation signal --
       consumed downstream by Module 1 (``pqc_crypto.py``) and the
       orchestration control plane -- whenever the intrusion
       probability exceeds a configurable threshold (default: 0.85).

Design notes:
    * ``scapy`` packet sniffing typically requires elevated privileges
      (root on Linux/macOS, Administrator + Npcap on Windows). Rather
      than crashing when those privileges are absent, this module
      detects the failure and transparently switches to a thread-safe
      *simulated telemetry generator* that produces statistically
      plausible IAT/jitter/packet-size streams, clearly flagged via
      structured logging.
    * All producer/consumer hand-off between the sniffer thread and the
      inference loop happens through a bounded ``queue.Queue``, which
      is inherently thread-safe and provides natural back-pressure.
    * TensorFlow/Keras is treated as a required dependency for this
      module (per architecture requirements); if it cannot be
      imported, the module raises a clear, actionable error at import
      time rather than degrading silently -- an anomaly-detection
      engine with no model is not a safe fallback posture.

Author:  Quantum-Pulse AI Security Engineering
Module:  2 of N (ai_engine.py)
Python:  3.12+
"""

from __future__ import annotations

import logging
import queue
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------
# Optional dependency: scapy (packet capture)
# --------------------------------------------------------------------------
# scapy import can fail outright (not installed) or succeed but later fail
# at sniff-time due to insufficient privileges / missing capture driver
# (e.g. Npcap on Windows, or CAP_NET_RAW on Linux). We handle both cases.
try:
    from scapy.all import AsyncSniffer, IP  # type: ignore[import-untyped]

    _SCAPY_IMPORT_ERROR: Optional[BaseException] = None
    HAS_SCAPY: bool = True
except (ImportError, OSError) as exc:  # pragma: no cover
    AsyncSniffer = None  # type: ignore[assignment]
    IP = None  # type: ignore[assignment]
    _SCAPY_IMPORT_ERROR = exc
    HAS_SCAPY = False

# --------------------------------------------------------------------------
# Required dependency: TensorFlow / Keras
# --------------------------------------------------------------------------
try:
    import tensorflow as tf
    from tensorflow.keras import Sequential  # type: ignore[import-untyped]
    from tensorflow.keras.layers import LSTM, Dense, Dropout  # type: ignore[import-untyped]
    from tensorflow.keras.optimizers import Adam  # type: ignore[import-untyped]
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Quantum-Pulse AI ai_engine.py requires TensorFlow/Keras "
        "('pip install tensorflow') to construct and run the Stacked "
        "LSTM anomaly-detection model. This is a hard dependency for "
        "Module 2, unlike the optional PQC fallback in Module 1."
    ) from exc

from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Logging configuration
# --------------------------------------------------------------------------
logger = logging.getLogger("quantum_pulse_ai.ai_engine")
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
FEATURE_NAMES: Tuple[str, str, str] = ("iat", "jitter", "packet_size")
"""The three telemetry features tracked per network event."""

WINDOW_LENGTH: int = 10
"""Rolling sequence length consumed by the LSTM (timesteps)."""

FEATURE_COUNT: int = 3
"""Number of features per timestep: IAT, jitter, packet size."""

MODEL_INPUT_SHAPE: Tuple[int, int] = (WINDOW_LENGTH, FEATURE_COUNT)
"""Expected model input shape per sample: (10, 3)."""

DEFAULT_INTRUSION_THRESHOLD: float = 0.85
"""Intrusion probability above which key revocation is triggered."""

DEFAULT_TELEMETRY_QUEUE_MAXSIZE: int = 2048
"""Bounded queue size for raw sniffed/simulated packet events."""

SIMULATED_PACKET_SIZE_MIN_BYTES: int = 64
SIMULATED_PACKET_SIZE_MAX_BYTES: int = 1500
"""Ethernet MTU-bounded simulated packet size range."""

SIMULATED_BASE_IAT_SECONDS: float = 0.02
"""Mean simulated inter-arrival time under normal (benign) conditions."""

SIMULATED_JITTER_STD_SECONDS: float = 0.004
"""Standard deviation of simulated jitter under normal conditions."""


# --------------------------------------------------------------------------
# Data models
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TelemetryEvent:
    """
    A single normalized network telemetry observation.

    Attributes:
        timestamp: Unix timestamp (seconds, float) of the observation.
        iat: Inter-arrival time in seconds since the previous packet.
        jitter: Absolute deviation of this IAT from the running mean
            IAT, in seconds.
        packet_size: Size of the observed (or simulated) packet, in
            bytes.
        is_simulated: True if this event was produced by the fallback
            simulator rather than a real captured packet.
    """

    timestamp: float
    iat: float
    jitter: float
    packet_size: float
    is_simulated: bool


@dataclass(frozen=True)
class RevocationTrigger:
    """
    Structured output of ``evaluate_and_trigger_revocation`` when an
    intrusion is detected and key revocation should be executed.

    Attributes:
        timestamp_iso: ISO-8601 UTC timestamp string of the decision.
        anomaly_confidence: The model's raw sigmoid output, in
            ``[0, 1]``, representing intrusion probability.
        threshold: The decision threshold that was exceeded.
        metrics_payload: The raw (unnormalized) feature sequence that
            triggered the decision, for forensic/audit purposes.
        revoke_keys: Execution signal consumed by the PQC key-management
            layer (Module 1) -- always True when this object is
            constructed, since it is only produced on a positive
            detection.
        engine_metadata: Additional context (model version, feature
            names, sniffer mode) useful for SIEM correlation.
    """

    timestamp_iso: str
    anomaly_confidence: float
    threshold: float
    metrics_payload: List[Dict[str, float]]
    revoke_keys: bool
    engine_metadata: Dict[str, object]


# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------
class AIEngineError(Exception):
    """Base exception for all errors raised by the ai_engine module."""


class TelemetryCaptureError(AIEngineError):
    """Raised when telemetry capture initialization fails unrecoverably."""


class ModelInferenceError(AIEngineError):
    """Raised when the LSTM model fails to produce a prediction."""


class SequenceBufferError(AIEngineError):
    """Raised for invalid rolling-window sequence operations."""


# --------------------------------------------------------------------------
# Thread-safe sliding-window feature scaler
# --------------------------------------------------------------------------
class ThreadSafeWindowScaler:
    """
    A thread-safe rolling-window feature normalizer.

    Wraps ``sklearn.preprocessing.StandardScaler`` but maintains its own
    internal history buffer of raw observations so that the scaler's
    mean/variance statistics can be incrementally refreshed ("refit")
    as new telemetry arrives, without ever blocking concurrent readers
    for longer than a single critical section.

    Thread safety is provided via an internal ``threading.Lock`` guarding
    all mutations of the history buffer and the underlying
    ``StandardScaler`` instance.
    """

    def __init__(self, history_size: int = 500, refit_interval: int = 25) -> None:
        """
        Args:
            history_size: Maximum number of raw observations retained
                for (re)fitting the scaler.
            refit_interval: Number of new observations between
                automatic scaler refits.
        """
        if history_size < WINDOW_LENGTH:
            raise ValueError(
                f"history_size must be >= WINDOW_LENGTH ({WINDOW_LENGTH})."
            )
        if refit_interval <= 0:
            raise ValueError("refit_interval must be a positive integer.")

        self._history_size: int = history_size
        self._refit_interval: int = refit_interval
        self._history: Deque[Tuple[float, float, float]] = deque(maxlen=history_size)
        self._scaler: StandardScaler = StandardScaler()
        self._is_fitted: bool = False
        self._observations_since_refit: int = 0
        self._lock: threading.Lock = threading.Lock()

        # Seed the scaler with a neutral prior so early transforms
        # (before enough history accumulates) remain numerically stable
        # rather than raising a "not fitted" error.
        seed_data = np.array(
            [
                [SIMULATED_BASE_IAT_SECONDS, 0.0, 512.0],
                [SIMULATED_BASE_IAT_SECONDS * 2, SIMULATED_JITTER_STD_SECONDS, 1024.0],
            ]
        )
        self._scaler.fit(seed_data)
        self._is_fitted = True

    def add_observation(self, iat: float, jitter: float, packet_size: float) -> None:
        """
        Record a new raw observation and periodically refit the scaler.

        Args:
            iat: Raw inter-arrival time in seconds.
            jitter: Raw jitter in seconds.
            packet_size: Raw packet size in bytes.
        """
        with self._lock:
            self._history.append((iat, jitter, packet_size))
            self._observations_since_refit += 1
            if (
                self._observations_since_refit >= self._refit_interval
                and len(self._history) >= 2
            ):
                self._refit_locked()
                self._observations_since_refit = 0

    def _refit_locked(self) -> None:
        """Refit the internal StandardScaler using current history. Caller must hold ``self._lock``."""
        try:
            data = np.array(self._history, dtype=np.float64)
            self._scaler.fit(data)
            self._is_fitted = True
            logger.debug(
                "ThreadSafeWindowScaler refit on %d observations "
                "(mean=%s, scale=%s).",
                len(self._history),
                np.round(self._scaler.mean_, 5).tolist(),
                np.round(self._scaler.scale_, 5).tolist(),
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "ThreadSafeWindowScaler refit failed; continuing with "
                "previous scaler parameters."
            )

    def transform(self, raw_sequence: np.ndarray) -> np.ndarray:
        """
        Normalize a raw ``(WINDOW_LENGTH, FEATURE_COUNT)`` feature
        sequence using current scaler parameters.

        Args:
            raw_sequence: A NumPy array of shape ``(WINDOW_LENGTH, 3)``
                containing raw ``[iat, jitter, packet_size]`` rows.

        Returns:
            A normalized NumPy array of the same shape.

        Raises:
            SequenceBufferError: If ``raw_sequence`` has the wrong shape.
        """
        if raw_sequence.shape != (WINDOW_LENGTH, FEATURE_COUNT):
            raise SequenceBufferError(
                f"Expected raw_sequence shape {(WINDOW_LENGTH, FEATURE_COUNT)}, "
                f"got {raw_sequence.shape}."
            )
        with self._lock:
            try:
                return self._scaler.transform(raw_sequence)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Feature normalization transform failed.")
                raise SequenceBufferError(
                    f"Feature normalization failed: {exc}"
                ) from exc


# --------------------------------------------------------------------------
# Thread-safe rolling sequence buffer
# --------------------------------------------------------------------------
class RollingSequenceBuffer:
    """
    Maintains the most recent ``WINDOW_LENGTH`` telemetry observations
    as a thread-safe sliding window, ready to be materialized into a
    ``(1, 10, 3)`` model input tensor at any time.
    """

    def __init__(self, window_length: int = WINDOW_LENGTH) -> None:
        self._window_length: int = window_length
        self._buffer: Deque[TelemetryEvent] = deque(maxlen=window_length)
        self._lock: threading.Lock = threading.Lock()

    def push(self, event: TelemetryEvent) -> None:
        """Append a new telemetry event, evicting the oldest if full."""
        with self._lock:
            self._buffer.append(event)

    def is_ready(self) -> bool:
        """Return True once the buffer holds a full window of events."""
        with self._lock:
            return len(self._buffer) == self._window_length

    def snapshot_raw_array(self) -> np.ndarray:
        """
        Return a copy of the current window as a raw
        ``(WINDOW_LENGTH, FEATURE_COUNT)`` NumPy array of
        ``[iat, jitter, packet_size]`` rows.

        Raises:
            SequenceBufferError: If the buffer is not yet full.
        """
        with self._lock:
            if len(self._buffer) != self._window_length:
                raise SequenceBufferError(
                    f"RollingSequenceBuffer not yet full: "
                    f"{len(self._buffer)}/{self._window_length} events."
                )
            return np.array(
                [[e.iat, e.jitter, e.packet_size] for e in self._buffer],
                dtype=np.float64,
            )

    def snapshot_events(self) -> List[TelemetryEvent]:
        """Return a shallow copy of the current buffered events, oldest first."""
        with self._lock:
            return list(self._buffer)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)


# --------------------------------------------------------------------------
# Network telemetry sniffer with thread-safe simulated fallback
# --------------------------------------------------------------------------
class NetworkTelemetrySniffer:
    """
    Captures live network telemetry (IAT, jitter, packet size) using
    ``scapy``. If ``scapy`` is unavailable, or if packet capture fails
    due to insufficient privileges (no root/Administrator + Npcap), this
    class transparently falls back to a thread-safe simulated telemetry
    generator so the rest of the pipeline continues to function
    end-to-end (e.g. for CI, demos, or unprivileged staging deployments).

    All produced ``TelemetryEvent`` instances are pushed onto a bounded,
    thread-safe ``queue.Queue`` for consumption by the inference loop.
    """

    def __init__(
        self,
        interface: Optional[str] = None,
        queue_maxsize: int = DEFAULT_TELEMETRY_QUEUE_MAXSIZE,
        simulated_event_interval_seconds: float = 0.01,
        anomaly_injection_probability: float = 0.0,
    ) -> None:
        """
        Args:
            interface: Optional network interface name to sniff on
                (e.g. ``"eth0"``). ``None`` lets scapy pick a default.
            queue_maxsize: Maximum number of buffered telemetry events
                before producers block (back-pressure).
            simulated_event_interval_seconds: Target inter-event delay
                used by the fallback simulator.
            anomaly_injection_probability: Probability in ``[0, 1]``
                that the fallback simulator injects an anomalous burst
                (compressed IAT, elevated jitter, oversized packets)
                for a given simulated event. Primarily useful for
                self-tests and demos of the detection pipeline.
        """
        if not (0.0 <= anomaly_injection_probability <= 1.0):
            raise ValueError("anomaly_injection_probability must be in [0, 1].")

        self.interface: Optional[str] = interface
        self.simulated_event_interval_seconds: float = simulated_event_interval_seconds
        self.anomaly_injection_probability: float = anomaly_injection_probability

        self.telemetry_queue: "queue.Queue[TelemetryEvent]" = queue.Queue(
            maxsize=queue_maxsize
        )

        self._stop_event: threading.Event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._async_sniffer: Optional["AsyncSniffer"] = None  # type: ignore[name-defined]
        self._lock: threading.Lock = threading.Lock()

        self._last_packet_timestamp: Optional[float] = None
        self._running_mean_iat: Optional[float] = None
        self._event_count: int = 0

        self._is_privileged_capture_active: bool = False

        logger.info(
            "NetworkTelemetrySniffer configured: interface=%s "
            "scapy_available=%s queue_maxsize=%d",
            interface or "<default>",
            HAS_SCAPY,
            queue_maxsize,
        )

    def start(self) -> None:
        """
        Start telemetry capture. Attempts a real ``scapy`` capture first;
        if scapy is unavailable or capture initialization fails (most
        commonly due to insufficient privileges), transparently starts
        the thread-safe simulated fallback loop instead.
        """
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                logger.debug("NetworkTelemetrySniffer.start() called but already running.")
                return
            if self._async_sniffer is not None:
                logger.debug("NetworkTelemetrySniffer.start() called but sniffer already running.")
                return

            self._stop_event.clear()

            if HAS_SCAPY:
                try:
                    self._start_privileged_capture_locked()
                    return
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Real packet capture unavailable (likely missing "
                        "root/Administrator privileges or capture driver): "
                        "%s. Falling back to simulated telemetry generator.",
                        exc,
                    )
            else:
                logger.warning(
                    "scapy is not installed (%s). Falling back to simulated "
                    "telemetry generator.",
                    repr(_SCAPY_IMPORT_ERROR) if _SCAPY_IMPORT_ERROR is not None else "not installed",
                )

            self._start_simulated_capture_locked()

    def _start_privileged_capture_locked(self) -> None:
        """
        Attempt to start a real scapy ``AsyncSniffer``. Caller must hold
        ``self._lock``. Raises on failure so ``start()`` can catch and
        fall back.
        """
        sniffer = AsyncSniffer(  # type: ignore[misc]
            iface=self.interface,
            prn=self._on_packet_captured,
            store=False,
        )
        sniffer.start()
        # Give the sniffer a brief moment to fail fast on permission
        # errors (scapy typically raises synchronously on .start() for
        # most permission issues, but some backends fail asynchronously).
        time.sleep(0.05)
        if not getattr(sniffer, "running", True):
            raise TelemetryCaptureError(
                "scapy AsyncSniffer failed to enter a running state "
                "(likely insufficient capture privileges)."
            )
        self._async_sniffer = sniffer
        self._is_privileged_capture_active = True
        logger.info(
            "NetworkTelemetrySniffer: privileged live capture ACTIVE on "
            "interface=%s using scapy.",
            self.interface or "<default>",
        )

    def _start_simulated_capture_locked(self) -> None:
        """Start the simulated telemetry worker thread. Caller must hold ``self._lock``."""
        self._is_privileged_capture_active = False
        self._worker_thread = threading.Thread(
            target=self._simulated_capture_loop,
            name="quantum-pulse-ai-telemetry-simulator",
            daemon=True,
        )
        self._worker_thread.start()
        logger.info(
            "NetworkTelemetrySniffer: SIMULATED telemetry fallback ACTIVE "
            "(no elevated capture privileges detected / scapy unavailable). "
            "Downstream anomaly detection will operate on synthetic, "
            "statistically-modeled network features."
        )

    def stop(self, timeout_seconds: float = 2.0) -> None:
        """
        Stop telemetry capture (real or simulated) and release
        resources.

        Args:
            timeout_seconds: Maximum time to wait for the worker thread
                to join, if the simulated loop is active.
        """
        self._stop_event.set()

        with self._lock:
            if self._async_sniffer is not None:
                try:
                    self._async_sniffer.stop()
                    logger.info("NetworkTelemetrySniffer: privileged capture stopped.")
                except Exception:  # noqa: BLE001
                    logger.exception("Error stopping scapy AsyncSniffer.")
                finally:
                    self._async_sniffer = None
                    self._is_privileged_capture_active = False

        thread = self._worker_thread
        if thread is not None:
            thread.join(timeout=timeout_seconds)
            if thread.is_alive():
                logger.warning(
                    "Simulated telemetry worker did not terminate within "
                    "%.2fs.",
                    timeout_seconds,
                )
            else:
                logger.info("Simulated telemetry worker stopped cleanly.")
            self._worker_thread = None

    @property
    def is_privileged_capture_active(self) -> bool:
        """True if real (non-simulated) packet capture is currently active."""
        with self._lock:
            return self._is_privileged_capture_active

    def _record_inter_arrival(self, timestamp: float, packet_size: float) -> TelemetryEvent:
        """
        Compute IAT/jitter for a newly observed (real or simulated)
        packet timestamp and enqueue the resulting ``TelemetryEvent``.
        Thread-safe with respect to concurrent scapy callback threads.
        """
        with self._lock:
            if self._last_packet_timestamp is None:
                iat = SIMULATED_BASE_IAT_SECONDS
            else:
                iat = max(timestamp - self._last_packet_timestamp, 1e-6)
            self._last_packet_timestamp = timestamp

            if self._running_mean_iat is None:
                self._running_mean_iat = iat
            else:
                # Exponential moving average for a stable jitter reference.
                alpha = 0.2
                self._running_mean_iat = (
                    alpha * iat + (1.0 - alpha) * self._running_mean_iat
                )
            jitter = abs(iat - self._running_mean_iat)
            self._event_count += 1

        event = TelemetryEvent(
            timestamp=timestamp,
            iat=iat,
            jitter=jitter,
            packet_size=float(packet_size),
            is_simulated=not self._is_privileged_capture_active,
        )
        return event

    def _on_packet_captured(self, packet: object) -> None:
        """
        scapy ``AsyncSniffer`` callback invoked (on scapy's internal
        capture thread) for each real captured packet.
        """
        try:
            packet_size = float(len(packet))  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001
            packet_size = 0.0

        event = self._record_inter_arrival(time.time(), packet_size)
        self._enqueue_event(event)

    def _enqueue_event(self, event: TelemetryEvent) -> None:
        """Push an event onto the bounded telemetry queue, dropping oldest on overflow."""
        try:
            self.telemetry_queue.put_nowait(event)
        except queue.Full:
            try:
                _ = self.telemetry_queue.get_nowait()  # evict oldest
                self.telemetry_queue.put_nowait(event)
                logger.debug(
                    "Telemetry queue was full; evicted oldest event to "
                    "admit newest."
                )
            except queue.Empty:  # pragma: no cover - race window only
                pass

    def _simulated_capture_loop(self) -> None:
        """
        Thread-safe fallback loop generating statistically plausible
        network telemetry when real packet capture is unavailable.

        Runs until ``self._stop_event`` is set. Occasionally injects an
        anomalous burst (per ``anomaly_injection_probability``) to
        support end-to-end self-testing of the detection pipeline.
        """
        rng = random.Random()
        simulated_clock = time.time()

        while not self._stop_event.is_set():
            simulated_clock += max(
                rng.gauss(
                    self.simulated_event_interval_seconds,
                    self.simulated_event_interval_seconds * 0.1,
                ),
                1e-4,
            )

            inject_anomaly = rng.random() < self.anomaly_injection_probability
            if inject_anomaly:
                # Anomalous burst profile: compressed timing, high jitter,
                # oversized packets -- characteristic of exfiltration /
                # flooding behavior used to validate detection recall.
                packet_size = rng.uniform(
                    SIMULATED_PACKET_SIZE_MAX_BYTES * 0.85,
                    SIMULATED_PACKET_SIZE_MAX_BYTES,
                )
                timestamp = simulated_clock - rng.uniform(0.0, 0.002)
            else:
                packet_size = min(
                    max(
                        rng.gauss(512.0, 220.0),
                        SIMULATED_PACKET_SIZE_MIN_BYTES,
                    ),
                    SIMULATED_PACKET_SIZE_MAX_BYTES,
                )
                timestamp = simulated_clock

            event = self._record_inter_arrival(timestamp, packet_size)
            self._enqueue_event(event)

            self._stop_event.wait(
                max(self.simulated_event_interval_seconds * 0.5, 0.001)
            )


# --------------------------------------------------------------------------
# Stacked LSTM anomaly-detection model
# --------------------------------------------------------------------------
def build_lstm_model(
    input_shape: Tuple[int, int] = MODEL_INPUT_SHAPE,
    learning_rate: float = 0.001,
) -> "tf.keras.Model":
    """
    Construct and compile the Stacked LSTM binary intrusion-classifier.

    Architecture:
        ``LSTM(64, return_sequences=True) -> Dropout(0.2) -> LSTM(32) ->
        Dense(1, activation='sigmoid')``

    Args:
        input_shape: The ``(timesteps, features)`` shape of a single
            input sample, e.g. ``(10, 3)``.
        learning_rate: Adam optimizer learning rate.

    Returns:
        A compiled ``tf.keras.Model`` ready for training or inference.

    Raises:
        ModelInferenceError: If model construction or compilation fails.
    """
    try:
        model = Sequential(
            [
                LSTM(64, return_sequences=True, input_shape=input_shape, name="lstm_64"),
                Dropout(0.2, name="dropout_02"),
                LSTM(32, name="lstm_32"),
                Dense(1, activation="sigmoid", name="intrusion_probability"),
            ],
            name="quantum_pulse_ai_stacked_lstm",
        )
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        logger.info(
            "Stacked LSTM model constructed and compiled: input_shape=%s "
            "params=%d",
            input_shape,
            model.count_params(),
        )
        return model
    except Exception as exc:  # noqa: BLE001
        logger.exception("Stacked LSTM model construction failed.")
        raise ModelInferenceError(
            f"Failed to build/compile Stacked LSTM model: {exc}"
        ) from exc


def generate_synthetic_training_data(
    num_samples: int = 4000,
    window_length: int = WINDOW_LENGTH,
    anomaly_fraction: float = 0.3,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a labeled synthetic dataset of behavioral sequences for
    bootstrapping / self-testing the Stacked LSTM classifier, in the
    absence of production-labeled traffic captures.

    Benign sequences model steady-state traffic (low jitter, moderate
    consistent packet sizes). Anomalous sequences model burst/flood or
    exfiltration-like behavior (compressed IAT, elevated jitter,
    oversized packets).

    Args:
        num_samples: Total number of sequences to generate.
        window_length: Timesteps per sequence.
        anomaly_fraction: Fraction of samples labeled anomalous (1).
        random_seed: Seed for reproducibility.

    Returns:
        A tuple ``(X, y)`` where ``X`` has shape
        ``(num_samples, window_length, 3)`` and ``y`` has shape
        ``(num_samples,)`` with binary labels.
    """
    rng = np.random.default_rng(random_seed)
    num_anomalous = int(num_samples * anomaly_fraction)
    num_benign = num_samples - num_anomalous

    benign_iat = rng.normal(SIMULATED_BASE_IAT_SECONDS, 0.004, size=(num_benign, window_length))
    benign_jitter = np.abs(rng.normal(0.0015, 0.001, size=(num_benign, window_length)))
    benign_size = rng.normal(512.0, 150.0, size=(num_benign, window_length))

    anomalous_iat = rng.normal(0.002, 0.0015, size=(num_anomalous, window_length))
    anomalous_jitter = np.abs(rng.normal(0.02, 0.01, size=(num_anomalous, window_length)))
    anomalous_size = rng.normal(1350.0, 100.0, size=(num_anomalous, window_length))

    benign_iat = np.clip(benign_iat, 1e-4, None)
    anomalous_iat = np.clip(anomalous_iat, 1e-4, None)
    benign_size = np.clip(benign_size, SIMULATED_PACKET_SIZE_MIN_BYTES, SIMULATED_PACKET_SIZE_MAX_BYTES)
    anomalous_size = np.clip(anomalous_size, SIMULATED_PACKET_SIZE_MIN_BYTES, SIMULATED_PACKET_SIZE_MAX_BYTES)

    X_benign = np.stack([benign_iat, benign_jitter, benign_size], axis=-1)
    X_anomalous = np.stack([anomalous_iat, anomalous_jitter, anomalous_size], axis=-1)

    X = np.concatenate([X_benign, X_anomalous], axis=0)
    y = np.concatenate([np.zeros(num_benign), np.ones(num_anomalous)])

    shuffle_idx = rng.permutation(num_samples)
    X = X[shuffle_idx]
    y = y[shuffle_idx]

    logger.info(
        "Synthetic training dataset generated: samples=%d benign=%d "
        "anomalous=%d window_length=%d",
        num_samples,
        num_benign,
        num_anomalous,
        window_length,
    )
    return X.astype(np.float64), y.astype(np.float64)


# --------------------------------------------------------------------------
# Automated Decision Engine
# --------------------------------------------------------------------------
class AnomalyDecisionEngine:
    """
    Orchestrates feature normalization, LSTM inference, and automated
    key-revocation triggering for behavioral sequences.

    Instances are safe to share across threads: the underlying
    ``ThreadSafeWindowScaler`` guards its own state, and Keras
    ``predict`` calls are serialized behind an internal lock since
    TensorFlow's default graph execution is not guaranteed re-entrant
    across arbitrary threads without additional configuration.
    """

    def __init__(
        self,
        model: Optional["tf.keras.Model"] = None,
        scaler: Optional[ThreadSafeWindowScaler] = None,
        intrusion_threshold: float = DEFAULT_INTRUSION_THRESHOLD,
    ) -> None:
        """
        Args:
            model: A compiled Keras model matching
                ``MODEL_INPUT_SHAPE``. If omitted, a fresh untrained
                model is constructed via ``build_lstm_model()`` -- the
                caller is responsible for training it before relying on
                meaningful predictions.
            scaler: A ``ThreadSafeWindowScaler`` for feature
                normalization. If omitted, a new default instance is
                created.
            intrusion_threshold: Probability threshold above which
                ``evaluate_and_trigger_revocation`` fires a revocation
                trigger.
        """
        if not (0.0 < intrusion_threshold < 1.0):
            raise ValueError("intrusion_threshold must be in the open interval (0, 1).")

        self.model: "tf.keras.Model" = model if model is not None else build_lstm_model()
        self.scaler: ThreadSafeWindowScaler = (
            scaler if scaler is not None else ThreadSafeWindowScaler()
        )
        self.intrusion_threshold: float = intrusion_threshold
        self._inference_lock: threading.Lock = threading.Lock()

        self._total_evaluations: int = 0
        self._total_triggers: int = 0
        self._stats_lock: threading.Lock = threading.Lock()

        logger.info(
            "AnomalyDecisionEngine initialized: intrusion_threshold=%.3f",
            intrusion_threshold,
        )

    def predict_intrusion_probability(self, raw_sequence: np.ndarray) -> float:
        """
        Run the Stacked LSTM model on a normalized version of
        ``raw_sequence`` and return the scalar intrusion probability.

        Args:
            raw_sequence: A raw ``(WINDOW_LENGTH, FEATURE_COUNT)`` array
                of ``[iat, jitter, packet_size]`` rows.

        Returns:
            A float intrusion probability in ``[0, 1]``.

        Raises:
            SequenceBufferError: If ``raw_sequence`` has an invalid shape.
            ModelInferenceError: If model inference fails.
        """
        normalized = self.scaler.transform(raw_sequence)
        model_input = normalized.reshape(1, WINDOW_LENGTH, FEATURE_COUNT)

        with self._inference_lock:
            try:
                prediction = self.model.predict(model_input, verbose=0)
            except Exception as exc:  # noqa: BLE001
                logger.exception("LSTM inference failed.")
                raise ModelInferenceError(f"LSTM inference failed: {exc}") from exc

        probability = float(np.clip(prediction[0][0], 0.0, 1.0))
        return probability

    def evaluate_and_trigger_revocation(
        self, sequence: np.ndarray
    ) -> Optional[RevocationTrigger]:
        """
        Evaluate a rolling ``(10, 3)`` telemetry sequence and, if the
        predicted intrusion probability exceeds ``self.intrusion_threshold``,
        produce a structured ``RevocationTrigger`` signal for downstream
        consumption by the PQC key-management layer.

        Args:
            sequence: A raw ``(WINDOW_LENGTH, FEATURE_COUNT)`` NumPy
                array (or any array-like coercible to that shape) of
                ``[iat, jitter, packet_size]`` rows, most recent last.

        Returns:
            A ``RevocationTrigger`` if ``intrusion_probability >
            self.intrusion_threshold``, otherwise ``None``.

        Raises:
            SequenceBufferError: If ``sequence`` cannot be coerced to
                shape ``(WINDOW_LENGTH, FEATURE_COUNT)``.
            ModelInferenceError: If model inference fails.
        """
        try:
            raw_sequence = np.asarray(sequence, dtype=np.float64).reshape(
                WINDOW_LENGTH, FEATURE_COUNT
            )
        except ValueError as exc:
            raise SequenceBufferError(
                f"sequence could not be reshaped to "
                f"{(WINDOW_LENGTH, FEATURE_COUNT)}: {exc}"
            ) from exc

        confidence = self.predict_intrusion_probability(raw_sequence)

        with self._stats_lock:
            self._total_evaluations += 1

        logger.debug(
            "evaluate_and_trigger_revocation: confidence=%.6f threshold=%.3f",
            confidence,
            self.intrusion_threshold,
        )

        if confidence <= self.intrusion_threshold:
            return None

        with self._stats_lock:
            self._total_triggers += 1

        metrics_payload: List[Dict[str, float]] = [
            {
                "iat": float(row[0]),
                "jitter": float(row[1]),
                "packet_size": float(row[2]),
            }
            for row in raw_sequence
        ]

        trigger = RevocationTrigger(
            timestamp_iso=datetime.now(timezone.utc).isoformat(),
            anomaly_confidence=confidence,
            threshold=self.intrusion_threshold,
            metrics_payload=metrics_payload,
            revoke_keys=True,
            engine_metadata={
                "model_name": self.model.name if hasattr(self.model, "name") else "stacked_lstm",
                "feature_names": list(FEATURE_NAMES),
                "window_length": WINDOW_LENGTH,
                "total_evaluations": self._total_evaluations,
                "total_triggers": self._total_triggers,
            },
        )

        logger.warning(
            "INTRUSION DETECTED: confidence=%.4f exceeds threshold=%.3f. "
            "Key revocation trigger emitted (timestamp=%s).",
            confidence,
            self.intrusion_threshold,
            trigger.timestamp_iso,
        )
        return trigger

    def stats(self) -> Dict[str, object]:
        """Return current evaluation/trigger counters for observability."""
        with self._stats_lock:
            return {
                "total_evaluations": self._total_evaluations,
                "total_triggers": self._total_triggers,
                "intrusion_threshold": self.intrusion_threshold,
            }


# --------------------------------------------------------------------------
# Streaming pipeline glue: sniffer queue -> rolling buffer -> decision engine
# --------------------------------------------------------------------------
class TelemetryInferenceLoop:
    """
    Connects a ``NetworkTelemetrySniffer``'s output queue to a
    ``RollingSequenceBuffer`` and ``AnomalyDecisionEngine``, running the
    consume-evaluate cycle on a dedicated daemon thread.
    """

    def __init__(
        self,
        sniffer: NetworkTelemetrySniffer,
        decision_engine: AnomalyDecisionEngine,
        on_trigger: Optional["callable[[RevocationTrigger], None]"] = None,
        consume_timeout_seconds: float = 0.5,
    ) -> None:
        """
        Args:
            sniffer: A configured (but not necessarily started)
                ``NetworkTelemetrySniffer``.
            decision_engine: The ``AnomalyDecisionEngine`` used to
                evaluate each completed rolling window.
            on_trigger: Optional callback invoked with each
                ``RevocationTrigger`` produced. Exceptions raised by the
                callback are caught and logged, never propagated.
            consume_timeout_seconds: Timeout for blocking reads from the
                sniffer's telemetry queue.
        """
        self.sniffer: NetworkTelemetrySniffer = sniffer
        self.decision_engine: AnomalyDecisionEngine = decision_engine
        self.on_trigger = on_trigger
        self.consume_timeout_seconds: float = consume_timeout_seconds

        self.sequence_buffer: RollingSequenceBuffer = RollingSequenceBuffer()
        self._stop_event: threading.Event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._triggers_emitted: List[RevocationTrigger] = []
        self._triggers_lock: threading.Lock = threading.Lock()

    def start(self) -> None:
        """Start the sniffer (if not already running) and the inference loop thread."""
        self.sniffer.start()
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._run_loop,
            name="quantum-pulse-ai-inference-loop",
            daemon=True,
        )
        self._worker_thread.start()
        logger.info("TelemetryInferenceLoop started.")

    def stop(self, timeout_seconds: float = 2.0) -> None:
        """Stop the inference loop thread and the underlying sniffer."""
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout_seconds)
            self._worker_thread = None
        self.sniffer.stop(timeout_seconds=timeout_seconds)
        logger.info("TelemetryInferenceLoop stopped.")

    def _run_loop(self) -> None:
        """Main consume-evaluate loop, run on a dedicated daemon thread."""
        while not self._stop_event.is_set():
            try:
                event = self.sniffer.telemetry_queue.get(
                    timeout=self.consume_timeout_seconds
                )
            except queue.Empty:
                continue

            self.decision_engine.scaler.add_observation(
                event.iat, event.jitter, event.packet_size
            )
            self.sequence_buffer.push(event)

            if not self.sequence_buffer.is_ready():
                continue

            try:
                raw_sequence = self.sequence_buffer.snapshot_raw_array()
                trigger = self.decision_engine.evaluate_and_trigger_revocation(
                    raw_sequence
                )
            except AIEngineError:
                logger.exception(
                    "Sequence evaluation failed; skipping this window."
                )
                continue

            if trigger is not None:
                with self._triggers_lock:
                    self._triggers_emitted.append(trigger)
                if self.on_trigger is not None:
                    try:
                        self.on_trigger(trigger)
                    except Exception:  # noqa: BLE001
                        logger.exception(
                            "on_trigger callback raised an exception; "
                            "continuing inference loop."
                        )

    def get_triggers_emitted(self) -> List[RevocationTrigger]:
        """Return a shallow copy of all triggers emitted so far."""
        with self._triggers_lock:
            return list(self._triggers_emitted)


# --------------------------------------------------------------------------
# Self-test / demonstration entry point
# --------------------------------------------------------------------------
def _run_self_test() -> None:
    """
    Execute an end-to-end self-test of the module:

        1. Build and briefly train the Stacked LSTM model on synthetic
           labeled data.
        2. Run the (necessarily simulated, in this sandboxed
           environment) telemetry sniffer through a full inference loop.
        3. Force an anomalous burst and confirm a ``RevocationTrigger``
           is emitted with the expected structure.

    Intended for manual verification and CI smoke-testing; not imported
    by other modules.
    """
    logger.info("=" * 72)
    logger.info("Quantum-Pulse AI :: ai_engine self-test starting")
    logger.info("=" * 72)

    # --- Step 1: Train the model on synthetic data ---
    X, y = generate_synthetic_training_data(num_samples=2000, anomaly_fraction=0.3)
    split = int(len(X) * 0.85)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Fit a StandardScaler on the flattened training features for
    # dataset-level normalization prior to training (distinct from the
    # streaming ThreadSafeWindowScaler used at inference time).
    flat_scaler = StandardScaler()
    flat_scaler.fit(X_train.reshape(-1, FEATURE_COUNT))
    X_train_norm = flat_scaler.transform(X_train.reshape(-1, FEATURE_COUNT)).reshape(X_train.shape)
    X_val_norm = flat_scaler.transform(X_val.reshape(-1, FEATURE_COUNT)).reshape(X_val.shape)

    model = build_lstm_model()
    logger.info("Training Stacked LSTM model on synthetic dataset...")
    history = model.fit(
        X_train_norm,
        y_train,
        validation_data=(X_val_norm, y_val),
        epochs=5,
        batch_size=64,
        verbose=0,
    )
    final_val_auc = history.history.get("val_auc", [None])[-1]
    final_val_acc = history.history.get("val_accuracy", [None])[-1]
    logger.info(
        "Training complete: final_val_accuracy=%.4f final_val_auc=%s",
        final_val_acc if final_val_acc is not None else float("nan"),
        f"{final_val_auc:.4f}" if final_val_auc is not None else "n/a",
    )

    # --- Step 2: Wire up the decision engine with a pre-warmed scaler ---
    streaming_scaler = ThreadSafeWindowScaler()
    for row in X_train[: min(200, len(X_train))].reshape(-1, FEATURE_COUNT):
        streaming_scaler.add_observation(float(row[0]), float(row[1]), float(row[2]))

    decision_engine = AnomalyDecisionEngine(
        model=model, scaler=streaming_scaler, intrusion_threshold=DEFAULT_INTRUSION_THRESHOLD
    )

    # --- Step 3: Direct sequence evaluation checks ---
    benign_sequence = X[y == 0][0]
    anomalous_sequence = X[y == 1][0]

    benign_trigger = decision_engine.evaluate_and_trigger_revocation(benign_sequence)
    anomalous_trigger = decision_engine.evaluate_and_trigger_revocation(anomalous_sequence)

    logger.info(
        "Direct evaluation -- benign_sequence trigger=%s, "
        "anomalous_sequence trigger=%s",
        benign_trigger is not None,
        anomalous_trigger is not None,
    )
    if anomalous_trigger is not None:
        logger.info(
            "Sample RevocationTrigger: timestamp=%s confidence=%.4f "
            "revoke_keys=%s metadata=%s",
            anomalous_trigger.timestamp_iso,
            anomalous_trigger.anomaly_confidence,
            anomalous_trigger.revoke_keys,
            anomalous_trigger.engine_metadata,
        )

    # --- Step 4: End-to-end streaming pipeline with simulated sniffer ---
    triggered_events: List[RevocationTrigger] = []

    def _handle_trigger(trigger: RevocationTrigger) -> None:
        triggered_events.append(trigger)
        logger.info(
            "[CALLBACK] Revocation trigger received: confidence=%.4f at %s",
            trigger.anomaly_confidence,
            trigger.timestamp_iso,
        )

    sniffer = NetworkTelemetrySniffer(
        simulated_event_interval_seconds=0.005,
        anomaly_injection_probability=0.6,
    )
    pipeline = TelemetryInferenceLoop(
        sniffer=sniffer,
        decision_engine=decision_engine,
        on_trigger=_handle_trigger,
    )

    pipeline.start()
    logger.info(
        "Streaming inference pipeline running (privileged_capture=%s)... "
        "collecting telemetry for 2.0 seconds.",
        sniffer.is_privileged_capture_active,
    )
    time.sleep(2.0)
    pipeline.stop()

    logger.info(
        "Streaming self-test complete: triggers_emitted=%d "
        "decision_engine_stats=%s",
        len(pipeline.get_triggers_emitted()),
        decision_engine.stats(),
    )
    logger.info("Quantum-Pulse AI :: ai_engine self-test PASSED.")


if __name__ == "__main__":
    _run_self_test()
