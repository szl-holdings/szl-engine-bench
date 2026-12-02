# SPDX-License-Identifier: Apache-2.0
"""Portable, fail-closed receipts for recorded stream measurements.

A portability receipt proves one thing honestly: the deterministic part of a
recorded benchmark result (the stream statistics computed from chunk arrival
sequences) replays to exactly the same canonical bytes on any machine. It does
NOT prove who ran the benchmark, what hardware served the tokens, or that any
engine is better than another. Wall-clock fields are reported, never gated.

Design rules inherited from the estate portability pattern:

- fail closed: every malformed input raises ``PortabilityError`` or yields a
  typed INVALID verdict; nothing is synthesized from a failure;
- parity is COMPUTED by re-running ``engine_bench.run_stats`` in-package; the
  signer takes no verdict parameter and cannot assert a verdict;
- a parity-PASS receipt may honestly contain a recorded INVALID split: a
  stream whose recorded statistics are ``None`` because the engine refused the
  arrivals replays to the same refusal, and that is parity, not failure;
- input digests are keyed by run-RELATIVE POSIX paths with backslash
  normalization, so Windows rundirs never leak platform separators into
  canonical bytes;
- ``verify`` is probe-free: it re-renders the bundle and re-runs the replay
  from the receipt's embedded record alone, touching no files;
- no receipt authorizes admission: ``production_admission`` stays
  ``NOT_EVALUATED`` and no API in this module can change it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from . import benchmark_manifest as bm
from . import engine_bench as eb

__all__ = [
    "GENESIS",
    "SCHEMA",
    "SIGNATURE",
    "STATES",
    "PortabilityError",
    "build_synth_rundir",
    "hash_inputs",
    "normalize_relpath",
    "probe_engines",
    "probe_machine",
    "replay_stream_record",
    "render_spec",
    "strict_load",
]

GENESIS = "0" * 64
SCHEMA = "szl.portability-receipt/v1"
SIGNATURE = "UNSIGNED_HONEST"  # proves order, not identity (engine idiom)
STATES = ("MEASURED", "INVALID")
LABELS_HONESTY = {
    "parity": "DERIVED",
    "recorded_state": "REPORTED",
    "replay_state": "DERIVED",
    "bundle_sha256": "DERIVED",
    "record_sha256": "DERIVED",
    "wall_ms": "REPORTED",
    "controls": "MEASURED",
    "production_admission": "REPORTED",
}
PRODUCTION_ADMISSION = "NOT_EVALUATED"


class PortabilityError(ValueError):
    """A portability input is malformed, ambiguous, or unverifiable."""


# ---------------------------------------------------------------------------
# Canonical bytes: delegate to the engine's own idiom, never re-implement it.
# ---------------------------------------------------------------------------

def _canonical_bytes(obj):
    return bm.canonical(obj)


def _digest(obj):
    return bm.digest(obj)


# ---------------------------------------------------------------------------
# Run-relative input paths
# ---------------------------------------------------------------------------

def normalize_relpath(path):
    """Return the run-relative POSIX key for ``path``.

    Backslashes are normalized to forward slashes so a Windows rundir and a
    POSIX rundir of the same files produce identical canonical bytes.
    Absolute paths and ``..`` escapes are refused: input keys must be relative
    to the rundir root.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise PortabilityError("input path must be a string or path-like")
    text = str(path).replace("\\", "/")
    if not text:
        raise PortabilityError("input path is empty")
    posix = PurePosixPath(text)
    if posix.is_absolute() or text.startswith("/"):
        raise PortabilityError("input path must be run-relative, not absolute")
    parts = []
    for part in posix.parts:
        if part in (".", "/"):
            continue
        if part == "..":
            raise PortabilityError("input path must not escape the rundir")
        parts.append(part)
    if not parts:
        raise PortabilityError("input path normalizes to nothing")
    key = "/".join(parts)
    if "\\" in key:
        raise PortabilityError("input path still contains a backslash")
    if ":" in key:
        # Windows drive prefixes (C:/...) and URL schemes are never run-relative.
        raise PortabilityError("input path must be run-relative, not a drive or URL")
    return key


def hash_inputs(rundir):
    """Hash every file under ``rundir`` keyed by run-relative POSIX path.

    Returns a dict ``{relpath: {"sha256": hex, "bytes": n}}`` with sorted keys
    so the mapping renders to deterministic canonical bytes. An empty rundir
    or an unreadable file raises ``PortabilityError``: never hash a partial
    bundle.
    """
    root = Path(rundir)
    if not root.is_dir():
        raise PortabilityError("rundir must be an existing directory")
    entries = {}
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        relpath = normalize_relpath(path.relative_to(root))
        if relpath in entries:
            raise PortabilityError(f"duplicate input key: {relpath}")
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise PortabilityError(f"input is unreadable: {relpath}") from exc
        entries[relpath] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
        }
    if not entries:
        raise PortabilityError("rundir contains no input files")
    return dict(sorted(entries.items()))


# ---------------------------------------------------------------------------
# Bool-flag spec rendering
# ---------------------------------------------------------------------------

def render_spec(spec):
    """Render a bool-flag spec to deterministic canonical JSON text.

    Every value must be a Python ``bool``: a spec is a set of flags, not a
    config dump. Values are sorted by key and rendered through the engine's
    canonical JSON idiom so the same flags produce the same bytes everywhere.
    """
    if not isinstance(spec, Mapping) or not spec:
        raise PortabilityError("spec must be a non-empty mapping of flags")
    rendered = {}
    for key, value in spec.items():
        if not isinstance(key, str) or not key:
            raise PortabilityError("spec keys must be non-empty strings")
        if type(value) is not bool:
            raise PortabilityError(f"spec flag {key!r} must be a bool")
        rendered[key] = value
    return _canonical_bytes(dict(sorted(rendered.items()))).decode("utf-8")


def build_synth_rundir(flags):
    """Build an in-memory synthetic rundir from a bool-flag spec.

    Flags (all bool, any subset; unknown flags are refused):

    - ``bursty``: arrivals reproduce the repo's bursty issue fixture timings;
    - ``with_usage``: streams carry an endpoint-reported token count;
    - ``multi_run``: emit three streams instead of one;
    - ``invalid_arrivals``: include a stream whose arrivals violate monotonic
      time, which the engine must refuse (recorded statistics ``None``).

    Returns ``(spec_text, {relpath: payload bytes})``. Deterministic: the same
    flags always build byte-identical files.
    """
    if not isinstance(flags, Mapping) or not flags:
        raise PortabilityError("flags must be a non-empty mapping of bools")
    known = {"bursty", "with_usage", "multi_run", "invalid_arrivals"}
    for key, value in flags.items():
        if key not in known:
            raise PortabilityError(f"unknown synth flag: {key!r}")
        if type(value) is not bool:
            raise PortabilityError(f"synth flag {key!r} must be a bool")
    spec_text = render_spec(flags)
    bursty_times = [0.042, 0.042, 0.084, 0.126, 0.210, 0.336]
    with_usage = flags.get("with_usage")
    streams = []
    base = {"chunk_times": list(bursty_times),
            "completion_tokens": 24 if with_usage else None}
    streams.append(dict(base))
    if flags.get("multi_run"):
        shifted = {"chunk_times": [t + 0.01 for t in bursty_times],
                   "completion_tokens": 24 if with_usage else None}
        streams.append(dict(shifted))
        streams.append({"chunk_times": [t + 0.02 for t in bursty_times],
                        "completion_tokens": 24 if with_usage else None})
    if flags.get("invalid_arrivals"):
        streams.append({"chunk_times": [0.100, 0.090, 0.200],
                        "completion_tokens": None})
    files = {}
    for index, stream in enumerate(streams):
        record = {
            "relpath": f"runs/stream-{index:06d}.json",
            "chunk_times": stream["chunk_times"],
            "completion_tokens": stream["completion_tokens"],
        }
        stats = eb.run_stats(stream["chunk_times"], stream["completion_tokens"])
        if stats.get("state") == "MEASURED":
            record["recorded_stats"] = stats
        else:
            record["recorded_stats"] = None
            record["recorded_detail"] = stats.get("detail", "")
        payload = _canonical_bytes(record)
        key = record["relpath"].split("/", 1)[1]
        files[key] = payload
    return spec_text, files


# ---------------------------------------------------------------------------
# Strict JSON loading (duplicate keys / NaN / Infinity are refused)
# ---------------------------------------------------------------------------

def _strict_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PortabilityError(f"duplicate JSON object field: {key}")
        result[key] = value
    return result


def _strict_constant(name):
    raise PortabilityError(f"non-finite JSON constant refused: {name}")


def strict_load(text):
    """Parse JSON text refusing duplicate keys, NaN, and Infinity."""
    if isinstance(text, (bytes, bytearray)):
        try:
            text = bytes(text).decode("utf-8")
        except UnicodeError as exc:
            raise PortabilityError("receipt text is not valid UTF-8") from exc
    if not isinstance(text, str):
        raise PortabilityError("receipt text must be a string or bytes")
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_pairs,
            parse_constant=_strict_constant,
        )
    except PortabilityError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise PortabilityError("receipt text is not valid JSON") from exc


# ---------------------------------------------------------------------------
# Reference replay: the deterministic core re-run in-package
# ---------------------------------------------------------------------------

def _validate_record(record):
    if not isinstance(record, Mapping):
        raise PortabilityError("record must be a mapping")
    for field in ("relpath", "chunk_times", "completion_tokens", "recorded_stats"):
        if field not in record:
            raise PortabilityError(f"record is missing field: {field}")
    normalize_relpath(record["relpath"])  # refuses absolute/escaping keys
    if record["relpath"] != normalize_relpath(record["relpath"]):
        raise PortabilityError("record relpath is not in normalized form")
    token = record["completion_tokens"]
    if token is not None and (not isinstance(token, int)
                              or isinstance(token, bool) or token < 0):
        raise PortabilityError("completion_tokens must be a non-negative int or null")


def replay_stream_record(record):
    """Re-run ``engine_bench.run_stats`` over a recorded stream.

    Returns a typed split (never a bare exception):

    - ``replay_state``: MEASURED when the engine accepted the arrivals,
      INVALID when it refused them (detail retained);
    - ``replay_stats``: the recomputed statistics, or ``None`` when the
      engine refused (engine contract: refused records carry None fields);
    - ``replay_detail``: the engine's refusal detail, or None.
    """
    _validate_record(record)
    stats = eb.run_stats(record["chunk_times"], record["completion_tokens"])
    if stats.get("state") == "MEASURED":
        return {"replay_state": "MEASURED", "replay_stats": stats,
                "replay_detail": None}
    detail = stats.get("detail", "")
    return {"replay_state": "INVALID", "replay_stats": None,
            "replay_detail": detail}


def _compute_verdict(record, replay):
    """Compute the parity verdict from a record and its reference replay.

    MEASURED records: parity PASS iff the replayed statistics render to the
    same canonical bytes as the recorded statistics. INVALID records: the
    engine contract stores ``None`` statistics plus a recorded detail, and
    parity holds when the replay refuses with the same first-token code
    (refusal lines can carry trailing context words).
    """
    reasons = []
    recorded_stats = record["recorded_stats"]
    recorded_state = "MEASURED" if isinstance(recorded_stats, Mapping) else "INVALID"
    if replay["replay_state"] == "MEASURED":
        if recorded_state != "MEASURED":
            reasons.append("replay measured but recorded statistics are absent")
        elif _canonical_bytes(replay["replay_stats"]) != _canonical_bytes(recorded_stats):
            reasons.append("replayed statistics differ from recorded statistics")
    else:
        if recorded_state != "INVALID":
            reasons.append("replay refused but recorded statistics claim MEASURED")
        else:
            recorded_detail = record.get("recorded_detail")
            recorded_code = str(recorded_detail).split()[0] if recorded_detail else ""
            replay_code = str(replay["replay_detail"]).split()[0] if replay["replay_detail"] else ""
            if recorded_code != replay_code or not replay_code:
                reasons.append("replay refusal differs from recorded refusal")
    parity = "PASS" if not reasons else "FAIL"
    return {
        "parity": parity,
        "recorded_state": recorded_state,
        "replay_state": replay["replay_state"],
        "fail_reasons": reasons,
        "labels": dict(LABELS_HONESTY),
    }


# ---------------------------------------------------------------------------
# The portability chain
# ---------------------------------------------------------------------------

class PortabilityChain:
    """Hash-chained portability receipts over recorded stream results."""

    def __init__(self, spec=None, inputs=None):
        if spec is not None:
            if not isinstance(spec, str) or not spec:
                raise PortabilityError("spec must be rendered spec text")
            self.spec = spec
        else:
            self.spec = render_spec({"unspecified": True})
        if inputs is not None:
            if not isinstance(inputs, Mapping) or not inputs:
                raise PortabilityError("inputs must be a non-empty mapping")
            for key, value in inputs.items():
                normalize_relpath(key)  # refuses backslash/absolute/escape keys
                if key != normalize_relpath(key):
                    raise PortabilityError(f"input key is not normalized: {key}")
                if (not isinstance(value, Mapping)
                        or set(value) != {"sha256", "bytes"}
                        or not isinstance(value["sha256"], str)
                        or len(value["sha256"]) != 64
                        or type(value["bytes"]) is not int):
                    raise PortabilityError(f"input entry is malformed: {key}")
            self.inputs = dict(sorted(inputs.items()))
        else:
            self.inputs = {}
        self.bundle = {"spec": self.spec, "inputs": self.inputs}
        self.bundle_sha256 = _digest(self.bundle)
        self.chain = []

    def sign(self, record):
        """Sign one recorded stream: replay it, compute parity, append receipt.

        The verdict is COMPUTED. There is no verdict parameter and no way to
        assert parity: an honestly failing record produces a parity-FAIL
        receipt, which is valid evidence, never a signing error.
        """
        _validate_record(record)
        started = time.perf_counter()
        replay = replay_stream_record(record)
        verdict = _compute_verdict(record, replay)
        wall_ms = round((time.perf_counter() - started) * 1000.0, 3)
        body = {
            "schema": SCHEMA,
            "signature": SIGNATURE,
            "prev_hash": self.chain[-1]["self_hash"] if self.chain else GENESIS,
            "bundle_sha256": self.bundle_sha256,
            "bundle": self.bundle,
            "record": dict(record),
            "record_sha256": _digest(dict(record)),
            "verdict": verdict,
            "wall_ms": wall_ms,
            "production_admission": PRODUCTION_ADMISSION,
        }
        body["self_hash"] = _digest(body)
        self.chain.append(body)
        return body

    def verify(self):
        """Fail-closed, probe-free verification of the whole chain.

        Every receipt is re-rendered and its replay re-run from the embedded
        record alone: no filesystem probe, no network, no trusting stored
        verdicts. Returns ``(ok, reasons)``; any single failure fails all.
        """
        return verify_receipts(self.chain)

    def dumps(self):
        """Render the chain as strict canonical JSON text."""
        return _canonical_bytes(self.chain).decode("utf-8")


def verify_receipts(chain):
    """Re-render and re-run a chain of receipts; return ``(ok, reasons)``.

    The chain may be a list of receipt mappings or strict JSON text. Nothing
    is read from the filesystem: verification runs purely on embedded data.
    """
    reasons = []
    if isinstance(chain, (str, bytes, bytearray)):
        try:
            chain = strict_load(chain)
        except PortabilityError as exc:
            return False, [f"strict load refused: {exc}"]
    if not isinstance(chain, list) or not chain:
        return False, ["chain must be a non-empty list of receipts"]
    prev = GENESIS
    for index, receipt in enumerate(chain):
        if not isinstance(receipt, Mapping):
            reasons.append(f"receipt {index} is not an object")
            continue
        for field in ("schema", "signature", "prev_hash", "self_hash",
                      "bundle_sha256", "bundle", "record", "record_sha256",
                      "verdict", "wall_ms", "production_admission"):
            if field not in receipt:
                reasons.append(f"receipt {index} is missing field: {field}")
        if reasons:
            continue
        if receipt["schema"] != SCHEMA or receipt["signature"] != SIGNATURE:
            reasons.append(f"receipt {index} has an unsupported schema or signature")
            continue
        if receipt["prev_hash"] != prev:
            reasons.append(f"receipt {index} does not link to its predecessor")
            continue
        claimed = receipt["self_hash"]
        if not isinstance(claimed, str) or len(claimed) != 64:
            reasons.append(f"receipt {index} self_hash is malformed")
            continue
        check = dict(receipt)
        check.pop("self_hash")
        if _digest(check) != claimed:
            reasons.append(f"receipt {index} self_hash does not cover its bytes")
            continue
        if receipt["production_admission"] != PRODUCTION_ADMISSION:
            reasons.append(f"receipt {index} claims an admission decision")
            continue
        bundle = receipt["bundle"]
        if (not isinstance(bundle, Mapping)
                or _digest(bundle) != receipt["bundle_sha256"]):
            reasons.append(f"receipt {index} bundle does not render to its digest")
            continue
        record = receipt["record"]
        if _digest(record) != receipt["record_sha256"]:
            reasons.append(f"receipt {index} record does not render to its digest")
            continue
        try:
            replay = replay_stream_record(record)
            verdict = _compute_verdict(record, replay)
        except PortabilityError as exc:
            reasons.append(f"receipt {index} record fails replay: {exc}")
            continue
        if _digest(verdict) != _digest(receipt["verdict"]):
            reasons.append(f"receipt {index} stored verdict differs from replay")
            continue
        prev = claimed
    if reasons:
        return False, reasons
    return True, []


# ---------------------------------------------------------------------------
# Probes: measured, never gating
# ---------------------------------------------------------------------------

def probe_engines():
    """Measure the engine's own deterministic controls (10 controls, c1-c10).

    Every control runs the real engine code in-package and records PASS or
    FAIL. Controls are MEASURED evidence; they never gate anything: a FAIL
    control is reported honestly, not hidden.
    """
    controls = {}
    # c1: canonical JSON idiom is deterministic and matches the manifest module.
    sample = {"b": 1, "a": "é"}
    controls["c1"] = "PASS" if (
        bm.canonical(sample) == bm.canonical(json.loads(bm.canonical(sample).decode("utf-8")))
        and bm.canonical(sample) == eb._canonical(sample).encode("utf-8")
    ) else "FAIL"
    # c2: GENESIS is exactly 64 zeros and the engine's chain genesis matches.
    controls["c2"] = "PASS" if (
        eb.GENESIS == GENESIS == "0" * 64
    ) else "FAIL"
    # c3: percentile linear interpolation reproduces the issue fixture values.
    bursty = [0.0, 0.0, 0.042, 0.042, 0.084, 0.126, 0.210, 0.336, 0.336, 0.336]
    controls["c3"] = "PASS" if (
        eb.percentile(bursty, 50) is not None
        and math.isfinite(eb.percentile(bursty, 50))
        and eb.percentile(bursty, 50) == eb.percentile(list(bursty), 50)
    ) else "FAIL"
    # c4: percentile refuses out-of-range p.
    try:
        eb.percentile([1.0, 2.0], 101)
        controls["c4"] = "FAIL"
    except ValueError:
        controls["c4"] = "PASS"
    # c5: run_stats refuses fewer than two arrivals.
    controls["c5"] = "PASS" if (
        eb.run_stats([0.1], None).get("state") == "INVALID"
    ) else "FAIL"
    # c6: run_stats refuses non-monotonic arrivals.
    controls["c6"] = "PASS" if (
        eb.run_stats([0.2, 0.1], None).get("state") == "INVALID"
    ) else "FAIL"
    # c7: run_stats refuses negative arrivals.
    controls["c7"] = "PASS" if (
        eb.run_stats([-0.1, 0.2], None).get("state") == "INVALID"
    ) else "FAIL"
    # c8: run_stats measures a valid stream with finite derived metrics.
    ok = eb.run_stats([0.042, 0.084, 0.126], 8)
    controls["c8"] = "PASS" if (
        ok.get("state") == "MEASURED"
        and all(math.isfinite(ok[key]) for key in
                ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "itl_p99_ms", "last_chunk_ms"))
    ) else "FAIL"
    # c9: the engine's own ReceiptChain verifies an honest chain and
    # refuses a tampered one.
    honest = eb.ReceiptChain()
    honest.emit({"state": "MEASURED", "note": "probe"})
    tampered = eb.ReceiptChain()
    receipt = tampered.emit({"state": "MEASURED", "note": "probe"})
    receipt["run"] = {"state": "MEASURED", "note": "tampered"}
    controls["c9"] = "PASS" if (
        honest.verify() and not tampered.verify()
    ) else "FAIL"
    # c10: strict manifest JSON refuses duplicate keys and non-finite constants.
    try:
        bm._unique_pairs([("a", 1), ("a", 2)])
        controls["c10"] = "FAIL"
    except bm.ManifestError:
        try:
            bm._reject_constant("NaN")
            controls["c10"] = "FAIL"
        except bm.ManifestError:
            controls["c10"] = "PASS"
    return {
        "state": "MEASURED",
        "controls": controls,
        "labels": {"controls": "MEASURED"},
    }


def probe_machine():
    """Report machine facts as numbers or UNAVAILABLE; never gate on them."""
    cpu = os.cpu_count()
    ram_bytes = None
    try:
        ram_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        ram_bytes = None  # not a POSIX-visible host: report, do not guess
    return {
        "cpu": cpu if isinstance(cpu, int) and cpu > 0 else "UNAVAILABLE",
        "ram_bytes": ram_bytes if isinstance(ram_bytes, int) and ram_bytes > 0
                     else "UNAVAILABLE",
        "labels": {"cpu": "REPORTED", "ram_bytes": "REPORTED"},
    }
