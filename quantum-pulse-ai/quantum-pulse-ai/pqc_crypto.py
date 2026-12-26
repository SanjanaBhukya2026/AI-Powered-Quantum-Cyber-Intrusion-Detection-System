"""
pqc_crypto.py
=============

Quantum-Pulse AI :: Module 1 -- Hybrid Post-Quantum Cryptography Engine
------------------------------------------------------------------------

This module implements the cryptographic core of the Quantum-Pulse AI
Software-Defined Security Architecture. It provides a hybrid encryption
scheme combining:

    * NIST ML-KEM-768 (FIPS 203, formerly CRYSTALS-Kyber-768) for
      quantum-resistant key encapsulation, via ``liboqs-python``.
    * AES-256-GCM (authenticated symmetric encryption) via
      ``cryptography.hazmat`` for bulk payload confidentiality and
      integrity.
    * HKDF-SHA256 (RFC 5869) to deterministically derive a 256-bit AES
      key from the ML-KEM shared secret.

To guarantee the architecture remains fully operational on platforms
where ``liboqs`` cannot be built (most commonly Windows hosts lacking a
C compiler / CMake toolchain), this module transparently degrades to a
classically-secure X25519-ECDH-based KEM substitute. The fallback is
NOT post-quantum secure and is clearly flagged via structured logging
so that operators and downstream anomaly-detection systems can react
accordingly.

A background ``KeyBufferPool`` continuously pre-computes KEM keypairs
on a worker thread so that emergency re-handshakes (e.g. triggered by
an intrusion-detection anomaly signal) can retrieve a fresh keypair in
sub-5-millisecond time, without incurring synchronous keygen latency.

Author:  Quantum-Pulse AI Security Engineering
Module:  1 of N (pqc_crypto.py)
Python:  3.12+
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Protocol, Tuple

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

# --------------------------------------------------------------------------
# Optional dependency: liboqs-python (Open Quantum Safe bindings)
# --------------------------------------------------------------------------
# liboqs-python requires the native `liboqs` C library to be compiled and
# available on the host. On many Windows developer machines (missing
# CMake / MSVC Build Tools) this import will fail. We catch broadly
# because the failure mode can surface as ImportError, OSError (missing
# shared library), or AttributeError (partially built bindings).
#
# On Windows dev boxes without CMake/MSVC, liboqs-python's auto-installer
# retries a full 48MB clone+build on EVERY failed `import oqs` (since a
# failed import isn't cached in sys.modules). Set QUANTUM_PULSE_SKIP_OQS=1
# to short-circuit straight to the fallback engine instead of eating that
# cost on every Streamlit rerun.
if os.environ.get("QUANTUM_PULSE_SKIP_OQS") == "1":
    oqs = None
    _OQS_IMPORT_ERROR = RuntimeError("QUANTUM_PULSE_SKIP_OQS=1 (skipped by config)")
    HAS_OQS = False
else:
    try:
        import oqs

        _OQS_IMPORT_ERROR = None
        HAS_OQS = True
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        oqs = None
        _OQS_IMPORT_ERROR = exc
        HAS_OQS = False


# --------------------------------------------------------------------------
# Logging configuration
# --------------------------------------------------------------------------
logger = logging.getLogger("quantum_pulse_ai.pqc_crypto")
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
KEM_ALGORITHM: str = "ML-KEM-768"
"""Target NIST FIPS 203 KEM algorithm identifier used with liboqs."""

FALLBACK_KEM_ALGORITHM: str = "X25519-ECDH-MOCK-KEM"
"""Identifier used when operating in fallback (non-PQC) mode."""

AES_KEY_LENGTH_BYTES: int = 32
"""AES-256 requires a 256-bit (32 byte) key."""

AES_GCM_NONCE_LENGTH_BYTES: int = 12
"""Standard recommended nonce length for AES-GCM (96 bits)."""

HKDF_INFO_CONTEXT: bytes = b"quantum-pulse-ai:pqc-key-derivation:v1"
"""Static HKDF context-binding string. Prevents key-reuse across contexts."""

DEFAULT_BUFFER_POOL_SIZE: int = 8
"""Default number of pre-computed keypairs held in the ephemeral pool."""

DEFAULT_BUFFER_POOL_REPLENISH_INTERVAL_SECONDS: float = 0.05
"""Polling interval for the background replenishment thread."""


# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------
class PQCCryptoError(Exception):
    """Base exception for all errors raised by the pqc_crypto module."""


class KeyGenerationError(PQCCryptoError):
    """Raised when a KEM keypair cannot be generated."""


class KeyEncapsulationError(PQCCryptoError):
    """Raised when KEM encapsulation (sender side) fails."""


class KeyDecapsulationError(PQCCryptoError):
    """Raised when KEM decapsulation (receiver side) fails."""


class PayloadEncryptionError(PQCCryptoError):
    """Raised when AES-256-GCM authenticated encryption fails."""


class PayloadDecryptionError(PQCCryptoError):
    """Raised when AES-256-GCM authenticated decryption/verification fails."""


class BufferPoolExhaustedError(PQCCryptoError):
    """Raised when the ephemeral key buffer pool cannot service a request."""


# --------------------------------------------------------------------------
# Data models
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PQCKeyPair:
    """
    An asymmetric KEM keypair, along with provenance metadata.

    Attributes:
        public_key: The public key bytes to be shared with peers.
        secret_key: The private key bytes. Must be stored securely and
            never transmitted.
        algorithm: The KEM algorithm identifier actually used
            (``KEM_ALGORITHM`` or ``FALLBACK_KEM_ALGORITHM``).
        is_post_quantum: True if this keypair was generated using a
            real post-quantum-secure algorithm (ML-KEM-768). False if
            generated via the classical fallback engine.
        created_at: Unix timestamp of keypair generation.
    """

    public_key: bytes
    secret_key: bytes
    algorithm: str
    is_post_quantum: bool
    created_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class EncryptedPayload:
    """
    A self-contained, transmittable encrypted message envelope.

    Attributes:
        kem_ciphertext: The KEM-encapsulated ciphertext. The recipient
            uses this together with their secret key to recover the
            shared secret.
        nonce: The AES-GCM nonce used for this specific message. Unique
            per encryption operation.
        ciphertext: The AES-256-GCM ciphertext, with the 16-byte
            authentication tag appended (standard `cryptography`
            AESGCM output format).
        kem_algorithm: The KEM algorithm identifier used to produce
            ``kem_ciphertext``.
        aead_algorithm: The symmetric AEAD algorithm identifier, always
            ``"AES-256-GCM"`` for this module.
        is_post_quantum: True if the KEM leg used real ML-KEM-768.
    """

    kem_ciphertext: bytes
    nonce: bytes
    ciphertext: bytes
    kem_algorithm: str
    aead_algorithm: str
    is_post_quantum: bool


# --------------------------------------------------------------------------
# KEM engine abstraction
# --------------------------------------------------------------------------
class _KemEngine(Protocol):
    """
    Structural protocol describing the minimal interface a KEM backend
    (real or fallback) must implement. This allows the rest of the
    module to remain agnostic to which concrete backend is active.
    """

    algorithm_name: str
    is_post_quantum: bool

    def generate_keypair(self) -> Tuple[bytes, bytes]:
        ...

    def encap_secret(self, peer_public_key: bytes) -> Tuple[bytes, bytes]:
        ...

    def decap_secret(self, secret_key: bytes, kem_ciphertext: bytes) -> bytes:
        ...


class RealMLKEMEngine:
    """
    Production KEM backend backed by ``liboqs-python`` implementing
    NIST ML-KEM-768 (FIPS 203). Only instantiated when ``HAS_OQS`` is
    True.
    """

    algorithm_name: str = KEM_ALGORITHM
    is_post_quantum: bool = True

    def __init__(self) -> None:
        if not HAS_OQS:
            raise KeyGenerationError(
                "RealMLKEMEngine requires liboqs-python, which is not "
                "available in this environment."
            )
        logger.debug("RealMLKEMEngine initialized using algorithm=%s", KEM_ALGORITHM)

    def generate_keypair(self) -> Tuple[bytes, bytes]:
        """
        Generate a fresh ML-KEM-768 keypair.

        Returns:
            A tuple of ``(public_key_bytes, secret_key_bytes)``.

        Raises:
            KeyGenerationError: If the underlying liboqs call fails.
        """
        try:
            with oqs.KeyEncapsulation(KEM_ALGORITHM) as kem:  # type: ignore[union-attr]
                public_key = kem.generate_keypair()
                secret_key = kem.export_secret_key()
                return bytes(public_key), bytes(secret_key)
        except Exception as exc:  # noqa: BLE001 - liboqs raises generic RuntimeError
            logger.exception("ML-KEM-768 keypair generation failed.")
            raise KeyGenerationError(
                f"Failed to generate {KEM_ALGORITHM} keypair: {exc}"
            ) from exc

    def encap_secret(self, peer_public_key: bytes) -> Tuple[bytes, bytes]:
        """
        Encapsulate a fresh shared secret against a peer's public key.

        Args:
            peer_public_key: The recipient's ML-KEM-768 public key.

        Returns:
            A tuple of ``(kem_ciphertext, shared_secret)``.

        Raises:
            KeyEncapsulationError: If encapsulation fails.
        """
        try:
            with oqs.KeyEncapsulation(KEM_ALGORITHM) as kem:  # type: ignore[union-attr]
                kem_ciphertext, shared_secret = kem.encap_secret(peer_public_key)
                return bytes(kem_ciphertext), bytes(shared_secret)
        except Exception as exc:  # noqa: BLE001
            logger.exception("ML-KEM-768 encapsulation failed.")
            raise KeyEncapsulationError(
                f"Failed to encapsulate secret using {KEM_ALGORITHM}: {exc}"
            ) from exc

    def decap_secret(self, secret_key: bytes, kem_ciphertext: bytes) -> bytes:
        """
        Decapsulate a shared secret using the recipient's secret key.

        Args:
            secret_key: The recipient's ML-KEM-768 secret key.
            kem_ciphertext: The KEM ciphertext produced by ``encap_secret``.

        Returns:
            The recovered shared secret bytes.

        Raises:
            KeyDecapsulationError: If decapsulation fails.
        """
        try:
            with oqs.KeyEncapsulation(  # type: ignore[union-attr]
                KEM_ALGORITHM, secret_key=secret_key
            ) as kem:
                shared_secret = kem.decap_secret(kem_ciphertext)
                return bytes(shared_secret)
        except Exception as exc:  # noqa: BLE001
            logger.exception("ML-KEM-768 decapsulation failed.")
            raise KeyDecapsulationError(
                f"Failed to decapsulate secret using {KEM_ALGORITHM}: {exc}"
            ) from exc


class FallbackECDHKemEngine:
    """
    Fallback KEM backend used when ``liboqs-python`` (and the native
    ``liboqs`` C library) is unavailable -- most commonly on Windows
    hosts lacking a CMake/C build toolchain.

    This engine emulates a KEM interface using X25519 Elliptic-Curve
    Diffie-Hellman, which is classically secure but provides NO
    protection against a cryptographically-relevant quantum adversary.

    Every method call is logged at WARNING level to make the degraded
    security posture unmistakable in audit logs and SIEM pipelines.
    """

    algorithm_name: str = FALLBACK_KEM_ALGORITHM
    is_post_quantum: bool = False

    def __init__(self) -> None:
        logger.warning(
            "PQC FALLBACK ACTIVE: liboqs-python / native liboqs library is "
            "unavailable (import error: %s). Quantum-Pulse AI is operating "
            "with a CLASSICAL (non-post-quantum) X25519-ECDH KEM substitute. "
            "This deployment does NOT provide quantum resistance until "
            "liboqs is correctly installed.",
            repr(_OQS_IMPORT_ERROR) if _OQS_IMPORT_ERROR is not None else "unknown",
        )

    def generate_keypair(self) -> Tuple[bytes, bytes]:
        """
        Generate a fresh X25519 keypair to stand in for an ML-KEM-768
        keypair.

        Returns:
            A tuple of ``(public_key_bytes, secret_key_bytes)``.

        Raises:
            KeyGenerationError: If key generation fails.
        """
        try:
            private_key = X25519PrivateKey.generate()
            public_key = private_key.public_key()
            secret_bytes = private_key.private_bytes(
                encoding=Encoding.Raw,
                format=PrivateFormat.Raw,
                encryption_algorithm=NoEncryption(),
            )
            public_bytes = public_key.public_bytes(
                encoding=Encoding.Raw, format=PublicFormat.Raw
            )
            return public_bytes, secret_bytes
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fallback X25519 keypair generation failed.")
            raise KeyGenerationError(
                f"Failed to generate fallback KEM keypair: {exc}"
            ) from exc

    def encap_secret(self, peer_public_key: bytes) -> Tuple[bytes, bytes]:
        """
        Emulate KEM encapsulation via an ephemeral X25519 ECDH exchange.

        An ephemeral X25519 keypair is generated, an ECDH shared secret
        is computed against the peer's static public key, and the
        ephemeral public key is returned as the "KEM ciphertext" (the
        value the peer needs to reconstruct the same shared secret).

        Args:
            peer_public_key: The recipient's raw X25519 public key bytes.

        Returns:
            A tuple of ``(kem_ciphertext, shared_secret)`` where
            ``kem_ciphertext`` is the ephemeral public key.

        Raises:
            KeyEncapsulationError: If the exchange fails.
        """
        try:
            peer_pub = X25519PublicKey.from_public_bytes(peer_public_key)
            ephemeral_private = X25519PrivateKey.generate()
            ephemeral_public_bytes = ephemeral_private.public_key().public_bytes(
                encoding=Encoding.Raw, format=PublicFormat.Raw
            )
            raw_shared_secret = ephemeral_private.exchange(peer_pub)

            # Normalize the raw ECDH output through SHA-256 so that the
            # returned "shared secret" has entropy characteristics
            # comparable to a genuine ML-KEM shared secret prior to HKDF.
            digest = hashes.Hash(hashes.SHA256())
            digest.update(raw_shared_secret)
            normalized_secret = digest.finalize()

            logger.warning(
                "Fallback KEM encapsulation performed (non-post-quantum "
                "X25519-ECDH). kem_ciphertext_len=%d",
                len(ephemeral_public_bytes),
            )
            return ephemeral_public_bytes, normalized_secret
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fallback X25519 encapsulation failed.")
            raise KeyEncapsulationError(
                f"Failed to encapsulate secret using fallback KEM: {exc}"
            ) from exc

    def decap_secret(self, secret_key: bytes, kem_ciphertext: bytes) -> bytes:
        """
        Emulate KEM decapsulation via X25519 ECDH.

        Args:
            secret_key: The recipient's raw static X25519 secret key bytes.
            kem_ciphertext: The ephemeral public key produced by
                ``encap_secret``.

        Returns:
            The recovered (normalized) shared secret bytes.

        Raises:
            KeyDecapsulationError: If the exchange fails.
        """
        try:
            static_private = X25519PrivateKey.from_private_bytes(secret_key)
            ephemeral_pub = X25519PublicKey.from_public_bytes(kem_ciphertext)
            raw_shared_secret = static_private.exchange(ephemeral_pub)

            digest = hashes.Hash(hashes.SHA256())
            digest.update(raw_shared_secret)
            normalized_secret = digest.finalize()

            logger.warning(
                "Fallback KEM decapsulation performed (non-post-quantum "
                "X25519-ECDH)."
            )
            return normalized_secret
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fallback X25519 decapsulation failed.")
            raise KeyDecapsulationError(
                f"Failed to decapsulate secret using fallback KEM: {exc}"
            ) from exc


def _build_kem_engine() -> _KemEngine:
    """
    Factory that selects the active KEM engine based on runtime
    availability of ``liboqs-python``.

    Returns:
        An instantiated ``RealMLKEMEngine`` if liboqs is available,
        otherwise a ``FallbackECDHKemEngine``.
    """
    if HAS_OQS:
        try:
            engine: _KemEngine = RealMLKEMEngine()
            logger.info(
                "Quantum-Pulse AI PQC engine initialized: algorithm=%s "
                "post_quantum=True backend=liboqs-python",
                KEM_ALGORITHM,
            )
            return engine
        except Exception:  # noqa: BLE001
            logger.exception(
                "liboqs-python was importable but engine initialization "
                "failed. Falling back to classical KEM substitute."
            )
    else:
        logger.warning(
            "liboqs-python not available (%s). Quantum-Pulse AI will use "
            "the classical fallback KEM engine (%s). Install liboqs-python "
            "with a working CMake/C toolchain to enable true post-quantum "
            "protection.",
            repr(_OQS_IMPORT_ERROR) if _OQS_IMPORT_ERROR is not None else "not installed",
            FALLBACK_KEM_ALGORITHM,
        )

    fallback_engine: _KemEngine = FallbackECDHKemEngine()
    logger.info(
        "Quantum-Pulse AI PQC engine initialized: algorithm=%s "
        "post_quantum=False backend=cryptography.hazmat(X25519)",
        FALLBACK_KEM_ALGORITHM,
    )
    return fallback_engine


# Module-level singleton KEM engine, resolved once at import time.
_KEM_ENGINE: _KemEngine = _build_kem_engine()


# --------------------------------------------------------------------------
# HKDF key derivation
# --------------------------------------------------------------------------
def _derive_aes_key(
    shared_secret: bytes,
    salt: Optional[bytes] = None,
    info: bytes = HKDF_INFO_CONTEXT,
) -> bytes:
    """
    Derive a 256-bit AES key from a KEM shared secret using
    HKDF-SHA256 (RFC 5869).

    Args:
        shared_secret: The raw shared secret produced by KEM
            encapsulation/decapsulation.
        salt: Optional HKDF salt. When omitted, HKDF uses an all-zero
            salt internally per RFC 5869 -- acceptable here because the
            shared secret itself is high-entropy and single-use.
        info: HKDF context-binding info string. Must match between
            sender and receiver.

    Returns:
        A 32-byte (256-bit) key suitable for use with AES-256-GCM.

    Raises:
        PQCCryptoError: If key derivation fails.
    """
    try:
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=AES_KEY_LENGTH_BYTES,
            salt=salt,
            info=info,
        )
        derived_key = hkdf.derive(shared_secret)
        logger.debug("HKDF-SHA256 derived a %d-byte AES key.", len(derived_key))
        return derived_key
    except Exception as exc:  # noqa: BLE001
        logger.exception("HKDF key derivation failed.")
        raise PQCCryptoError(f"HKDF key derivation failed: {exc}") from exc


# --------------------------------------------------------------------------
# Ephemeral Key Buffer Pool
# --------------------------------------------------------------------------
class KeyBufferPool:
    """
    A thread-safe background pool of pre-computed KEM keypairs.

    Anomaly-triggered re-handshakes cannot tolerate the latency of a
    synchronous keygen call (particularly for ML-KEM-768 under liboqs,
    or under heavy system load). ``KeyBufferPool`` runs a daemon
    worker thread that continuously tops up an internal queue of
    ready-to-use ``PQCKeyPair`` instances so that ``get_keypair()``
    can typically return in well under 5 milliseconds.

    Usage:
        >>> pool = KeyBufferPool(pool_size=8)
        >>> pool.start()
        >>> keypair = pool.get_keypair()  # near-instant
        >>> pool.stop()

    Attributes:
        pool_size: Target number of buffered keypairs to maintain.
        replenish_interval_seconds: Sleep interval for the worker loop.
    """

    def __init__(
        self,
        pool_size: int = DEFAULT_BUFFER_POOL_SIZE,
        replenish_interval_seconds: float = DEFAULT_BUFFER_POOL_REPLENISH_INTERVAL_SECONDS,
    ) -> None:
        if pool_size <= 0:
            raise ValueError("pool_size must be a positive integer.")
        if replenish_interval_seconds <= 0:
            raise ValueError("replenish_interval_seconds must be positive.")

        self.pool_size: int = pool_size
        self.replenish_interval_seconds: float = replenish_interval_seconds

        self._queue: "queue.Queue[PQCKeyPair]" = queue.Queue(maxsize=pool_size)
        self._stop_event: threading.Event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._lock: threading.Lock = threading.Lock()
        self._total_generated: int = 0
        self._total_served: int = 0
        self._total_synchronous_fallbacks: int = 0

        logger.info(
            "KeyBufferPool configured: pool_size=%d replenish_interval=%.3fs "
            "algorithm=%s",
            self.pool_size,
            self.replenish_interval_seconds,
            _KEM_ENGINE.algorithm_name,
        )

    def start(self) -> None:
        """
        Start the background replenishment worker thread. Idempotent:
        calling ``start()`` when already running is a safe no-op.
        """
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                logger.debug("KeyBufferPool.start() called but worker already running.")
                return

            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._replenish_loop,
                name="quantum-pulse-ai-keybufferpool-worker",
                daemon=True,
            )
            self._worker_thread.start()
            logger.info("KeyBufferPool worker thread started.")

    def stop(self, timeout_seconds: float = 2.0) -> None:
        """
        Signal the background worker thread to stop and wait for it to
        terminate.

        Args:
            timeout_seconds: Maximum time to wait for the worker thread
                to join before returning.
        """
        self._stop_event.set()
        thread = self._worker_thread
        if thread is not None:
            thread.join(timeout=timeout_seconds)
            if thread.is_alive():
                logger.warning(
                    "KeyBufferPool worker thread did not terminate within "
                    "%.2fs.",
                    timeout_seconds,
                )
            else:
                logger.info("KeyBufferPool worker thread stopped cleanly.")
        self._worker_thread = None

    def _replenish_loop(self) -> None:
        """
        Background loop that keeps the internal queue topped up to
        ``pool_size``. Runs until ``_stop_event`` is set.
        """
        while not self._stop_event.is_set():
            if self._queue.qsize() < self.pool_size:
                try:
                    keypair = self._generate_keypair()
                    self._queue.put_nowait(keypair)
                except queue.Full:
                    logger.debug("KeyBufferPool queue became full during replenish.")
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "KeyBufferPool background keypair generation failed; "
                        "will retry on next cycle."
                    )
            self._stop_event.wait(self.replenish_interval_seconds)

    def _generate_keypair(self) -> PQCKeyPair:
        """Generate a single fresh ``PQCKeyPair`` via the active KEM engine."""
        public_key, secret_key = _KEM_ENGINE.generate_keypair()
        with self._lock:
            self._total_generated += 1
        return PQCKeyPair(
            public_key=public_key,
            secret_key=secret_key,
            algorithm=_KEM_ENGINE.algorithm_name,
            is_post_quantum=_KEM_ENGINE.is_post_quantum,
        )

    def get_keypair(self, timeout_seconds: float = 0.0) -> PQCKeyPair:
        """
        Retrieve a ready-to-use keypair from the buffer, enabling
        near-instant (<5ms typical) anomaly-triggered re-handshakes.

        If the buffer is empty, this method falls back to synchronous
        on-demand generation (logged as a WARNING, since it indicates
        the pool is under-provisioned for current demand) rather than
        raising an exception.

        Args:
            timeout_seconds: How long to wait for a buffered keypair to
                become available before falling back to synchronous
                generation. Defaults to 0 (return immediately if the
                buffer is empty).

        Returns:
            A ``PQCKeyPair`` ready for use.

        Raises:
            BufferPoolExhaustedError: If both the buffer is empty and
                synchronous fallback generation also fails.
        """
        start_time = time.perf_counter()
        try:
            keypair = self._queue.get(timeout=timeout_seconds) if timeout_seconds > 0 else self._queue.get_nowait()
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            with self._lock:
                self._total_served += 1
            logger.debug(
                "KeyBufferPool served buffered keypair in %.3fms "
                "(remaining_buffered=%d).",
                elapsed_ms,
                self._queue.qsize(),
            )
            return keypair
        except queue.Empty:
            logger.warning(
                "KeyBufferPool buffer exhausted; falling back to synchronous "
                "keypair generation. Consider increasing pool_size or "
                "replenish_interval_seconds."
            )
            try:
                keypair = self._generate_keypair()
            except Exception as exc:  # noqa: BLE001
                logger.exception("Synchronous fallback keypair generation failed.")
                raise BufferPoolExhaustedError(
                    f"KeyBufferPool exhausted and synchronous fallback "
                    f"generation failed: {exc}"
                ) from exc
            with self._lock:
                self._total_served += 1
                self._total_synchronous_fallbacks += 1
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            logger.info(
                "Synchronous fallback keypair generated in %.3fms.", elapsed_ms
            )
            return keypair

    def stats(self) -> dict:
        """
        Return current operational statistics for observability /
        monitoring dashboards.

        Returns:
            A dictionary containing pool sizing, throughput, and
            fallback-rate metrics.
        """
        with self._lock:
            return {
                "pool_size_target": self.pool_size,
                "current_buffered": self._queue.qsize(),
                "total_generated": self._total_generated,
                "total_served": self._total_served,
                "total_synchronous_fallbacks": self._total_synchronous_fallbacks,
                "algorithm": _KEM_ENGINE.algorithm_name,
                "is_post_quantum": _KEM_ENGINE.is_post_quantum,
                "worker_alive": bool(
                    self._worker_thread is not None and self._worker_thread.is_alive()
                ),
            }

    def __enter__(self) -> "KeyBufferPool":
        self.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.stop()


# --------------------------------------------------------------------------
# High-level functional wrappers
# --------------------------------------------------------------------------
def generate_pqc_keys(pool: Optional[KeyBufferPool] = None) -> PQCKeyPair:
    """
    Generate (or retrieve) a hybrid PQC keypair.

    If a ``KeyBufferPool`` is supplied, a pre-computed keypair is
    retrieved from it (near-instant). Otherwise, a keypair is generated
    synchronously via the active KEM engine.

    Args:
        pool: An optional started ``KeyBufferPool`` to draw from.

    Returns:
        A ``PQCKeyPair`` containing the public/secret key material and
        provenance metadata.

    Raises:
        KeyGenerationError: If synchronous generation fails.
        BufferPoolExhaustedError: If pool retrieval fails entirely.
    """
    if pool is not None:
        logger.debug("generate_pqc_keys() sourcing keypair from KeyBufferPool.")
        return pool.get_keypair()

    logger.debug("generate_pqc_keys() performing synchronous keypair generation.")
    public_key, secret_key = _KEM_ENGINE.generate_keypair()
    return PQCKeyPair(
        public_key=public_key,
        secret_key=secret_key,
        algorithm=_KEM_ENGINE.algorithm_name,
        is_post_quantum=_KEM_ENGINE.is_post_quantum,
    )


def encapsulate_and_encrypt_payload(
    peer_public_key: bytes,
    plaintext: bytes,
    aad: Optional[bytes] = None,
) -> EncryptedPayload:
    """
    Perform a full hybrid encrypt operation: KEM-encapsulate a fresh
    shared secret against the peer's public key, derive an AES-256 key
    via HKDF-SHA256, and encrypt ``plaintext`` with AES-256-GCM.

    Args:
        peer_public_key: The recipient's KEM public key (as produced by
            ``generate_pqc_keys()``).
        plaintext: The raw message bytes to encrypt.
        aad: Optional additional authenticated data (AAD) to bind into
            the AES-GCM authentication tag without being encrypted
            (e.g. a routing header or message sequence number).

    Returns:
        An ``EncryptedPayload`` envelope ready for transmission.

    Raises:
        KeyEncapsulationError: If KEM encapsulation fails.
        PayloadEncryptionError: If AES-256-GCM encryption fails.
    """
    if not isinstance(plaintext, (bytes, bytearray)):
        raise PayloadEncryptionError("plaintext must be bytes or bytearray.")

    logger.debug(
        "encapsulate_and_encrypt_payload() starting: plaintext_len=%d "
        "aad_present=%s algorithm=%s",
        len(plaintext),
        aad is not None,
        _KEM_ENGINE.algorithm_name,
    )

    kem_ciphertext, shared_secret = _KEM_ENGINE.encap_secret(peer_public_key)

    try:
        aes_key = _derive_aes_key(shared_secret)
        nonce = os.urandom(AES_GCM_NONCE_LENGTH_BYTES)
        aesgcm = AESGCM(aes_key)
        ciphertext = aesgcm.encrypt(nonce, bytes(plaintext), aad)
    except PQCCryptoError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("AES-256-GCM encryption failed.")
        raise PayloadEncryptionError(f"AES-256-GCM encryption failed: {exc}") from exc
    finally:
        # Best-effort scrubbing of sensitive intermediate material.
        shared_secret = b"\x00" * len(shared_secret)

    logger.info(
        "Payload encrypted successfully: kem_algorithm=%s post_quantum=%s "
        "ciphertext_len=%d",
        _KEM_ENGINE.algorithm_name,
        _KEM_ENGINE.is_post_quantum,
        len(ciphertext),
    )

    return EncryptedPayload(
        kem_ciphertext=kem_ciphertext,
        nonce=nonce,
        ciphertext=ciphertext,
        kem_algorithm=_KEM_ENGINE.algorithm_name,
        aead_algorithm="AES-256-GCM",
        is_post_quantum=_KEM_ENGINE.is_post_quantum,
    )


def decapsulate_and_decrypt_payload(
    secret_key: bytes,
    payload: EncryptedPayload,
    aad: Optional[bytes] = None,
) -> bytes:
    """
    Perform a full hybrid decrypt operation: KEM-decapsulate the shared
    secret using the local secret key, re-derive the AES-256 key via
    HKDF-SHA256, and decrypt/verify ``payload`` with AES-256-GCM.

    Args:
        secret_key: The local KEM secret key corresponding to the
            public key that was used during encapsulation.
        payload: The ``EncryptedPayload`` envelope received from a peer.
        aad: Optional additional authenticated data. Must exactly match
            the ``aad`` supplied during encryption, or authentication
            will fail.

    Returns:
        The decrypted plaintext bytes.

    Raises:
        KeyDecapsulationError: If KEM decapsulation fails.
        PayloadDecryptionError: If AES-256-GCM decryption or tag
            verification fails (e.g. tampering, wrong key, wrong AAD).
    """
    if not isinstance(payload, EncryptedPayload):
        raise PayloadDecryptionError(
            "payload must be an EncryptedPayload instance."
        )

    logger.debug(
        "decapsulate_and_decrypt_payload() starting: kem_algorithm=%s "
        "ciphertext_len=%d aad_present=%s",
        payload.kem_algorithm,
        len(payload.ciphertext),
        aad is not None,
    )

    shared_secret = _KEM_ENGINE.decap_secret(secret_key, payload.kem_ciphertext)

    try:
        aes_key = _derive_aes_key(shared_secret)
        aesgcm = AESGCM(aes_key)
        plaintext = aesgcm.decrypt(payload.nonce, payload.ciphertext, aad)
    except InvalidTag as exc:
        logger.error(
            "AES-256-GCM authentication FAILED: payload integrity could not "
            "be verified (tampering, key mismatch, or AAD mismatch)."
        )
        raise PayloadDecryptionError(
            "AES-256-GCM authentication tag verification failed. The "
            "payload may have been tampered with, or the wrong key/AAD "
            "was used."
        ) from exc
    except PQCCryptoError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("AES-256-GCM decryption failed.")
        raise PayloadDecryptionError(f"AES-256-GCM decryption failed: {exc}") from exc
    finally:
        shared_secret = b"\x00" * len(shared_secret)

    logger.info(
        "Payload decrypted and authenticated successfully: "
        "kem_algorithm=%s plaintext_len=%d",
        payload.kem_algorithm,
        len(plaintext),
    )
    return plaintext


# --------------------------------------------------------------------------
# Self-test / demonstration entry point
# --------------------------------------------------------------------------
def _run_self_test() -> None:
    """
    Execute an end-to-end round-trip self-test of the module: keypair
    generation (via buffer pool), hybrid encryption, and hybrid
    decryption with tamper detection. Intended for manual verification
    and CI smoke-testing; not imported by other modules.
    """
    logger.info("=" * 72)
    logger.info("Quantum-Pulse AI :: pqc_crypto self-test starting")
    logger.info("Active KEM engine: %s (post_quantum=%s)", _KEM_ENGINE.algorithm_name, _KEM_ENGINE.is_post_quantum)
    logger.info("=" * 72)

    pool = KeyBufferPool(pool_size=4, replenish_interval_seconds=0.02)
    pool.start()
    time.sleep(0.25)  # allow the pool to pre-fill

    try:
        # Recipient generates a keypair from the buffer pool.
        t0 = time.perf_counter()
        recipient_keys = generate_pqc_keys(pool=pool)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Recipient keypair retrieved from pool in %.3fms "
            "(algorithm=%s, public_key_len=%d, secret_key_len=%d)",
            elapsed_ms,
            recipient_keys.algorithm,
            len(recipient_keys.public_key),
            len(recipient_keys.secret_key),
        )

        # Sender encrypts a message for the recipient.
        message = b"Quantum-Pulse AI: anomaly-triggered secure re-handshake payload."
        aad = b"quantum-pulse-ai:module-1:self-test"
        envelope = encapsulate_and_encrypt_payload(
            peer_public_key=recipient_keys.public_key,
            plaintext=message,
            aad=aad,
        )
        logger.info(
            "Envelope produced: kem_ciphertext_len=%d nonce_len=%d "
            "ciphertext_len=%d",
            len(envelope.kem_ciphertext),
            len(envelope.nonce),
            len(envelope.ciphertext),
        )

        # Recipient decrypts the message.
        recovered = decapsulate_and_decrypt_payload(
            secret_key=recipient_keys.secret_key,
            payload=envelope,
            aad=aad,
        )
        assert recovered == message, "Round-trip plaintext mismatch!"
        logger.info("Round-trip decryption verified: plaintext matches original.")

        # Tamper-detection check: flip a bit in the ciphertext.
        tampered_ciphertext = bytearray(envelope.ciphertext)
        tampered_ciphertext[0] ^= 0xFF
        tampered_envelope = EncryptedPayload(
            kem_ciphertext=envelope.kem_ciphertext,
            nonce=envelope.nonce,
            ciphertext=bytes(tampered_ciphertext),
            kem_algorithm=envelope.kem_algorithm,
            aead_algorithm=envelope.aead_algorithm,
            is_post_quantum=envelope.is_post_quantum,
        )
        try:
            decapsulate_and_decrypt_payload(
                secret_key=recipient_keys.secret_key,
                payload=tampered_envelope,
                aad=aad,
            )
            raise AssertionError("Tampered ciphertext was incorrectly accepted!")
        except PayloadDecryptionError:
            logger.info("Tamper-detection verified: modified ciphertext correctly rejected.")

        # Anomaly-triggered instant re-handshake demonstration.
        t0 = time.perf_counter()
        fresh_keys = generate_pqc_keys(pool=pool)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Anomaly re-handshake keypair retrieved in %.3fms (target: <5ms "
            "when pool is warm).",
            elapsed_ms,
        )

        logger.info("KeyBufferPool stats: %s", pool.stats())
        logger.info("Quantum-Pulse AI :: pqc_crypto self-test PASSED.")
    finally:
        pool.stop()


if __name__ == "__main__":
    _run_self_test()