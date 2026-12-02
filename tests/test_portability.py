# SPDX-License-Identifier: Apache-2.0
"""Portability receipt tests: replay parity, chain integrity, honest probes.

Covers the full contract: computed verdicts (never asserted), fail-closed
strict loading, run-relative input keying with Windows normalization, the
UNSIGNED_HONEST chain on GENESIS, probe-free verification, and the rule that
no receipt authorizes admission.
"""
from __future__ import annotations

import json

import pytest

from szl_engine_bench import engine_bench as eb
from szl_engine_bench import portability as pt


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BURSTY = [0.042, 0.042, 0.084, 0.126, 0.210, 0.336]


def _measured_record(times=None, tokens=None):
    times = BURSTY if times is None else times
    stats = eb.run_stats(times, tokens)
    assert stats["state"] == "MEASURED"
    return {
        "relpath": "runs/stream-000000.json",
        "chunk_times": list(times),
        "completion_tokens": tokens,
        "recorded_stats": stats,
    }


def _invalid_record(times=(0.2, 0.1)):
    stats = eb.run_stats(times, None)
    assert stats["state"] == "INVALID"
    return {
        "relpath": "runs/stream-000001.json",
        "chunk_times": list(times),
        "completion_tokens": None,
        "recorded_stats": None,
        "recorded_detail": stats["detail"],
    }


# ---------------------------------------------------------------------------
# normalize_relpath: Windows separators never enter canonical bytes
# ---------------------------------------------------------------------------

def test_normalize_converts_backslashes_to_posix_separators():
    assert pt.normalize_relpath("runs\\stream-000000.json") == "runs/stream-000000.json"


def test_normalize_strips_dot_components_and_rejects_absolute_paths():
    assert pt.normalize_relpath("./runs/./x.json") == "runs/x.json"
    with pytest.raises(pt.PortabilityError):
        pt.normalize_relpath("/abs/path.json")
    with pytest.raises(pt.PortabilityError):
        pt.normalize_relpath("C:\\abs\\path.json")


def test_normalize_rejects_parent_escape_and_empty_paths():
    with pytest.raises(pt.PortabilityError):
        pt.normalize_relpath("runs/../../etc/passwd")
    with pytest.raises(pt.PortabilityError):
        pt.normalize_relpath("")
    with pytest.raises(pt.PortabilityError):
        pt.normalize_relpath(".")


def test_normalize_rejects_non_string_input():
    with pytest.raises(pt.PortabilityError):
        pt.normalize_relpath(42)
    with pytest.raises(pt.PortabilityError):
        pt.normalize_relpath(None)


# ---------------------------------------------------------------------------
# hash_inputs: run-relative keys, byte-exact, sorted
# ---------------------------------------------------------------------------

def test_hash_inputs_keys_by_run_relative_path(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "a.json").write_bytes(b'{"x":1}')
    (tmp_path / "b.json").write_bytes(b'{"y":2}')
    inputs = pt.hash_inputs(tmp_path)
    assert sorted(inputs) == ["b.json", "runs/a.json"]
    assert inputs["b.json"]["bytes"] == 7
    assert len(inputs["b.json"]["sha256"]) == 64


def test_hash_inputs_is_deterministic_across_write_order(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    for root in (first, second):
        (root / "runs").mkdir(parents=True)
    first.joinpath("runs", "a.json").write_bytes(b"payload")
    second.joinpath("runs", "a.json").write_bytes(b"payload")
    first.joinpath("z.json").write_bytes(b"z")
    second.joinpath("z.json").write_bytes(b"z")
    assert pt.hash_inputs(first) == pt.hash_inputs(second)


def test_hash_inputs_rejects_empty_and_missing_rundirs(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(pt.PortabilityError):
        pt.hash_inputs(empty)
    with pytest.raises(pt.PortabilityError):
        pt.hash_inputs(tmp_path / "does-not-exist")


def test_hash_inputs_keys_match_between_platform_spellings(tmp_path):
    rundir = tmp_path / "rundir"
    (rundir / "runs").mkdir(parents=True)
    target = rundir / "runs" / "stream.json"
    target.write_bytes(b"data")
    inputs = pt.hash_inputs(rundir)
    key = pt.normalize_relpath("runs\\stream.json")
    assert key == "runs/stream.json"
    assert key in inputs


# ---------------------------------------------------------------------------
# render_spec: bool flags only, deterministic render
# ---------------------------------------------------------------------------

def test_render_spec_accepts_bool_flags_and_sorts_keys():
    text = pt.render_spec({"bursty": True, "with_usage": False})
    assert json.loads(text) == {"bursty": True, "with_usage": False}
    assert text == pt.render_spec({"with_usage": False, "bursty": True})


def test_render_spec_rejects_non_bool_values_and_bad_keys():
    with pytest.raises(pt.PortabilityError):
        pt.render_spec({"bursty": 1})
    with pytest.raises(pt.PortabilityError):
        pt.render_spec({"": True})
    with pytest.raises(pt.PortabilityError):
        pt.render_spec({})
    with pytest.raises(pt.PortabilityError):
        pt.render_spec("not-a-mapping")


def test_render_spec_uses_engine_canonical_bytes():
    text = pt.render_spec({"flag": True})
    assert text == eb._canonical({"flag": True})


# ---------------------------------------------------------------------------
# build_synth_rundir
# ---------------------------------------------------------------------------

def test_build_synth_rundir_is_deterministic_for_same_flags():
    spec_a, files_a = pt.build_synth_rundir({"bursty": True, "with_usage": True})
    spec_b, files_b = pt.build_synth_rundir({"bursty": True, "with_usage": True})
    assert spec_a == spec_b
    assert files_a == files_b


def test_build_synth_rundir_multi_run_adds_streams_and_invalid_is_refused():
    _, single = pt.build_synth_rundir({"bursty": True})
    _, multi = pt.build_synth_rundir({"bursty": True, "multi_run": True})
    assert len(multi) == 3 and len(single) == 1
    _, invalid = pt.build_synth_rundir({"bursty": True, "invalid_arrivals": True})
    last = json.loads(invalid["stream-000001.json"])
    assert last["recorded_stats"] is None
    assert last["recorded_detail"]


def test_build_synth_rundir_rejects_unknown_and_non_bool_flags():
    with pytest.raises(pt.PortabilityError):
        pt.build_synth_rundir({"nope": True})
    with pytest.raises(pt.PortabilityError):
        pt.build_synth_rundir({"bursty": "yes"})
    with pytest.raises(pt.PortabilityError):
        pt.build_synth_rundir({})


def test_build_synth_rundir_records_replay_to_engine_statistics():
    _, files = pt.build_synth_rundir({"bursty": True, "with_usage": True})
    record = json.loads(next(iter(files.values())))
    replay = pt.replay_stream_record(record)
    assert replay["replay_state"] == "MEASURED"
    assert pt._canonical_bytes(replay["replay_stats"]) == pt._canonical_bytes(
        record["recorded_stats"]
    )


# ---------------------------------------------------------------------------
# strict_load: duplicate keys / NaN / Infinity refused
# ---------------------------------------------------------------------------

def test_strict_load_accepts_valid_text_and_roundtrips():
    value = pt.strict_load('{"a": 1, "b": [true, null]}')
    assert value == {"a": 1, "b": [True, None]}
    assert pt.strict_load(b'{"a": 1}') == {"a": 1}


def test_strict_load_refuses_duplicate_object_keys():
    with pytest.raises(pt.PortabilityError):
        pt.strict_load('{"a": 1, "a": 2}')


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_load_refuses_non_finite_constants(constant):
    with pytest.raises(pt.PortabilityError):
        pt.strict_load('{"a": ' + constant + '}')


def test_strict_load_refuses_invalid_json_bytes_and_wrong_types():
    with pytest.raises(pt.PortabilityError):
        pt.strict_load(b"\xff\xfe not utf-8")
    with pytest.raises(pt.PortabilityError):
        pt.strict_load("{not json")
    with pytest.raises(pt.PortabilityError):
        pt.strict_load(42)


# ---------------------------------------------------------------------------
# replay_stream_record: the deterministic core re-run in-package
# ---------------------------------------------------------------------------

def test_replay_reproduces_recorded_measured_statistics():
    record = _measured_record()
    replay = pt.replay_stream_record(record)
    assert replay["replay_state"] == "MEASURED"
    assert replay["replay_stats"] == record["recorded_stats"]


def test_replay_is_deterministic_for_identical_float_inputs():
    record = _measured_record()
    first = pt.replay_stream_record(record)
    second = pt.replay_stream_record(json.loads(pt._canonical_bytes(record)))
    assert pt._canonical_bytes(first) == pt._canonical_bytes(second)


def test_replay_refuses_engine_invalid_arrivals_with_none_stats():
    record = _invalid_record()
    replay = pt.replay_stream_record(record)
    assert replay["replay_state"] == "INVALID"
    assert replay["replay_stats"] is None
    assert replay["replay_detail"] == record["recorded_detail"]


def test_replay_rejects_malformed_records():
    good = _measured_record()
    with pytest.raises(pt.PortabilityError):
        pt.replay_stream_record({"relpath": good["relpath"]})
    with pytest.raises(pt.PortabilityError):
        pt.replay_stream_record("not-a-mapping")
    with pytest.raises(pt.PortabilityError):
        pt.replay_stream_record({**good, "relpath": "/abs/path.json"})
    with pytest.raises(pt.PortabilityError):
        pt.replay_stream_record({**good, "relpath": "runs\\bad.json"})
    with pytest.raises(pt.PortabilityError):
        pt.replay_stream_record({**good, "completion_tokens": -1})
    with pytest.raises(pt.PortabilityError):
        pt.replay_stream_record({**good, "completion_tokens": True})


# ---------------------------------------------------------------------------
# sign: parity is computed, never asserted
# ---------------------------------------------------------------------------

def test_sign_computes_parity_pass_for_honest_measured_record():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    receipt = chain.sign(_measured_record())
    assert receipt["verdict"]["parity"] == "PASS"
    assert receipt["verdict"]["recorded_state"] == "MEASURED"
    assert receipt["verdict"]["replay_state"] == "MEASURED"
    assert receipt["verdict"]["fail_reasons"] == []


def test_sign_computes_parity_fail_for_tampered_statistics():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    record = _measured_record()
    record["recorded_stats"]["ttft_ms"] = 0.111
    receipt = chain.sign(record)
    assert receipt["verdict"]["parity"] == "FAIL"
    assert receipt["verdict"]["fail_reasons"]


def test_sign_parity_pass_for_honest_invalid_split():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    receipt = chain.sign(_invalid_record())
    assert receipt["verdict"]["parity"] == "PASS"
    assert receipt["verdict"]["recorded_state"] == "INVALID"
    assert receipt["verdict"]["replay_state"] == "INVALID"


def test_sign_parity_fail_when_invalid_detail_code_differs():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    record = _invalid_record()
    record["recorded_detail"] = "totally different refusal"
    receipt = chain.sign(record)
    assert receipt["verdict"]["parity"] == "FAIL"


def test_sign_parity_fail_when_refused_replay_but_recorded_measured():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    record = _measured_record()
    record["chunk_times"] = [0.5, 0.4]  # arrival edits invalidate the stats
    receipt = chain.sign(record)
    assert receipt["verdict"]["parity"] == "FAIL"


def test_sign_reports_wall_ms_but_never_gates_on_it():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    receipt = chain.sign(_measured_record())
    assert isinstance(receipt["wall_ms"], (int, float))
    assert receipt["verdict"]["parity"] == "PASS"  # timing never influenced parity


def test_sign_rejects_malformed_records_and_bad_constructor_inputs():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    with pytest.raises(pt.PortabilityError):
        chain.sign("not-a-record")
    with pytest.raises(pt.PortabilityError):
        pt.PortabilityChain(spec="")
    with pytest.raises(pt.PortabilityError):
        pt.PortabilityChain(inputs={})
    with pytest.raises(pt.PortabilityError):
        pt.PortabilityChain(inputs={"runs\\a.json": {"sha256": "0" * 64, "bytes": 1}})
    with pytest.raises(pt.PortabilityError):
        pt.PortabilityChain(inputs={"a.json": {"sha256": "short", "bytes": 1}})
    with pytest.raises(pt.PortabilityError):
        pt.PortabilityChain(inputs={"a.json": {"sha256": "0" * 64, "bytes": True}})


# ---------------------------------------------------------------------------
# the chain: GENESIS, links, self_hash coverage
# ---------------------------------------------------------------------------

def test_chain_first_receipt_links_to_genesis_of_64_zeros():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    receipt = chain.sign(_measured_record())
    assert receipt["prev_hash"] == pt.GENESIS == "0" * 64
    assert receipt["schema"] == pt.SCHEMA
    assert receipt["signature"] == "UNSIGNED_HONEST"


def test_chain_links_each_receipt_to_its_predecessor():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    first = chain.sign(_measured_record())
    second = chain.sign(_invalid_record())
    assert second["prev_hash"] == first["self_hash"]
    assert len(chain.chain) == 2


def test_self_hash_covers_receipt_bytes_excluding_itself():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    receipt = chain.sign(_measured_record())
    body = dict(receipt)
    claimed = body.pop("self_hash")
    assert pt._digest(body) == claimed


def test_verify_passes_for_honest_chain_of_mixed_records():
    chain = pt.PortabilityChain(
        spec=pt.render_spec({"bursty": True}),
        inputs={"runs/stream-000000.json": {"sha256": "ab" * 32, "bytes": 10}},
    )
    chain.sign(_measured_record())
    chain.sign(_invalid_record())
    ok, reasons = chain.verify()
    assert ok, reasons


def test_verify_catches_tampered_record_statistics():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    chain.sign(_measured_record())
    chain.chain[-1]["record"]["recorded_stats"]["ttft_ms"] = 999.0
    ok, reasons = chain.verify()
    assert not ok and any("self_hash" in reason for reason in reasons)


def test_verify_catches_broken_links_and_reordering():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    chain.sign(_measured_record())
    chain.sign(_invalid_record())
    chain.chain[1]["prev_hash"] = "f" * 64
    ok, reasons = chain.verify()
    assert not ok and any("predecessor" in reason for reason in reasons)


def test_verify_catches_a_forged_verdict():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    record = _measured_record()
    record["recorded_stats"]["ttft_ms"] = 0.5  # honest parity FAIL
    receipt = chain.sign(record)
    receipt["verdict"]["parity"] = "PASS"  # forged afterwards
    ok, reasons = chain.verify()
    assert not ok
    assert any("self_hash" in reason or "verdict" in reason for reason in reasons)


def test_verify_catches_tampered_bundle_and_record_digests():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    chain.sign(_measured_record())
    tampered = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    tampered.sign(_measured_record())
    receipt = tampered.chain[-1]
    receipt["bundle"] = dict(receipt["bundle"], spec=pt.render_spec({"other": True}))
    body = dict(receipt)
    body.pop("self_hash")
    receipt["self_hash"] = pt._digest(body)  # properly re-signed forgery
    ok, reasons = tampered.verify()
    assert not ok and any("bundle" in reason for reason in reasons)


def test_verify_refuses_receipt_claiming_admission():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    chain.sign(_measured_record())
    receipt = chain.chain[-1]
    receipt["production_admission"] = "APPROVED"
    body = dict(receipt)
    body.pop("self_hash")
    receipt["self_hash"] = pt._digest(body)  # properly re-signed forgery
    ok, reasons = chain.verify()
    assert not ok and any("admission" in reason for reason in reasons)


def test_verify_is_probe_free_after_source_files_disappear(tmp_path):
    rundir = tmp_path / "rundir"
    (rundir / "runs").mkdir(parents=True)
    (rundir / "runs" / "stream-000000.json").write_bytes(b"inputs")
    inputs = pt.hash_inputs(rundir)
    chain = pt.PortabilityChain(
        spec=pt.render_spec({"bursty": True}), inputs=inputs
    )
    chain.sign(_measured_record())
    ok_before, _ = chain.verify()
    (rundir / "runs" / "stream-000000.json").unlink()
    ok_after, reasons = chain.verify()
    assert ok_before and ok_after, reasons


def test_verify_accepts_strict_serialized_chain_text():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    chain.sign(_measured_record())
    chain.sign(_invalid_record())
    ok, reasons = pt.verify_receipts(chain.dumps())
    assert ok, reasons


def test_verify_refuses_malformed_chain_inputs():
    ok, reasons = pt.verify_receipts([])
    assert not ok
    ok, reasons = pt.verify_receipts("{}")
    assert not ok
    ok, reasons = pt.verify_receipts('{"a": 1, "a": 2}')
    assert not ok and any("strict load" in reason for reason in reasons)
    ok, reasons = pt.verify_receipts([{"not": "a receipt"}])
    assert not ok


# ---------------------------------------------------------------------------
# receipts stay honest
# ---------------------------------------------------------------------------

def test_receipt_carries_labels_honesty_map_and_no_admission():
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    receipt = chain.sign(_measured_record())
    assert receipt["verdict"]["labels"]["parity"] == "DERIVED"
    assert receipt["verdict"]["labels"]["recorded_state"] == "REPORTED"
    assert receipt["verdict"]["labels"]["replay_state"] == "DERIVED"
    assert receipt["production_admission"] == "NOT_EVALUATED"
    assert "authorize" not in dir(chain)
    assert "promote" not in dir(chain)


def test_receipt_embeds_bundle_with_spec_and_inputs():
    inputs = {"runs/a.json": {"sha256": "cd" * 32, "bytes": 3}}
    chain = pt.PortabilityChain(
        spec=pt.render_spec({"bursty": True, "with_usage": True}),
        inputs=inputs,
    )
    receipt = chain.sign(_measured_record())
    assert receipt["bundle"]["spec"] == pt.render_spec(
        {"bursty": True, "with_usage": True}
    )
    assert receipt["bundle"]["inputs"] == inputs
    assert receipt["bundle_sha256"] == pt._digest(receipt["bundle"])


def test_default_spec_is_explicit_not_silent():
    chain = pt.PortabilityChain()
    receipt = chain.sign(_measured_record())
    assert json.loads(chain.spec) == {"unspecified": True}
    assert receipt["verdict"]["parity"] == "PASS"


def test_portability_chain_interops_with_engine_receipt_chain():
    engine_chain = eb.ReceiptChain()
    chain = pt.PortabilityChain(spec=pt.render_spec({"bursty": True}))
    portability_receipt = chain.sign(_measured_record())
    engine_receipt = engine_chain.emit(
        {"type": "portability", "self_hash": portability_receipt["self_hash"]}
    )
    assert engine_chain.verify()
    ok, reasons = chain.verify()
    assert ok, reasons


# ---------------------------------------------------------------------------
# probes: measured, never gating
# ---------------------------------------------------------------------------

def test_probe_engines_measures_ten_controls_and_is_deterministic():
    first = pt.probe_engines()
    second = pt.probe_engines()
    assert first["state"] == "MEASURED"
    assert set(first["controls"]) == {f"c{i}" for i in range(1, 11)}
    assert set(first["controls"].values()) <= {"PASS", "FAIL"}
    assert first == second


def test_probe_engines_controls_pass_on_the_untouched_engine():
    probe = pt.probe_engines()
    failed = {name: result for name, result in probe["controls"].items()
              if result != "PASS"}
    assert failed == {}


def test_probe_engines_reports_failures_instead_of_raising():
    original = eb.run_stats
    try:
        eb.run_stats = lambda *args, **kwargs: {"state": "INVALID", "detail": "sabotaged"}
        probe = pt.probe_engines()
        assert probe["state"] == "MEASURED"  # the probe itself measured honestly
        assert probe["controls"]["c8"] == "FAIL"  # MEASURED control no longer passes
    finally:
        eb.run_stats = original
    assert pt.probe_engines()["controls"]["c8"] == "PASS"


def test_probe_machine_reports_number_or_unavailable_never_gates():
    machine = pt.probe_machine()
    assert machine["cpu"] == "UNAVAILABLE" or (
        isinstance(machine["cpu"], int) and machine["cpu"] > 0
    )
    assert machine["ram_bytes"] == "UNAVAILABLE" or (
        isinstance(machine["ram_bytes"], int) and machine["ram_bytes"] > 0
    )
    assert machine["labels"] == {"cpu": "REPORTED", "ram_bytes": "REPORTED"}


def test_states_and_genesis_match_the_engine_contract():
    assert pt.STATES == ("MEASURED", "INVALID")
    assert pt.GENESIS == eb.GENESIS
    assert pt.SIGNATURE == "UNSIGNED_HONEST"
    assert pt.PRODUCTION_ADMISSION == "NOT_EVALUATED"
