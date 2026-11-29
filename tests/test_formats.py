from __future__ import annotations

import ipaddress

import pytest

from idasearch.frontend import (
    IPv4Spec,
    IPv6Spec,
    MacSpec,
    MagicSpec,
    PatternCategory,
)
from idasearch.ir import BytesTerm, TextTerm
from idasearch.model import SearchCandidate
from idasearch.parse import PatternLocator


def only_candidate(candidates: list[SearchCandidate]) -> SearchCandidate:
    [candidate] = candidates
    return candidate


class TestIPv4Spec:
    def test_canonical_address_emits_network_bytes(self):
        candidate = only_candidate(IPv4Spec.parse("192.0.2.42"))

        assert candidate.term == BytesTerm(b"\xc0\x00\x02\x2a")
        assert candidate.meaning.type_id == "ipv4"
        assert candidate.meaning.type_name == "IPv4"

    @pytest.mark.parametrize(
        "value",
        ["192.168.001.1", "256.1.2.3", "1.2.3", "1.2.3.4:80"],
    )
    def test_noncanonical_or_invalid_address_is_rejected(self, value):
        with pytest.raises(ValueError, match="IPv4"):
            IPv4Spec.parse(value)


class TestIPv6Spec:
    def test_compressed_address_emits_sixteen_network_bytes(self):
        candidate = only_candidate(IPv6Spec.parse("2001:db8::1"))

        assert candidate.term == BytesTerm(ipaddress.IPv6Address("2001:db8::1").packed)
        assert candidate.meaning.type_id == "ipv6"

    def test_ipv4_mapped_address_is_accepted(self):
        candidate = only_candidate(IPv6Spec.parse("::ffff:192.0.2.42"))

        assert candidate.term.data == ipaddress.IPv6Address("::ffff:192.0.2.42").packed

    @pytest.mark.parametrize(
        "value",
        ["fe80::1%en0", "2001:::1", "2001:db8::1/64", "not-an-ip"],
    )
    def test_scope_and_nonaddresses_are_rejected(self, value):
        with pytest.raises(ValueError, match="IPv6"):
            IPv6Spec.parse(value)


class TestMacSpec:
    @pytest.mark.parametrize(
        "value",
        [
            "00:11:22:aa:BB:ff",
            "00-11-22-AA-BB-FF",
            "0011.22aa.bBfF",
        ],
    )
    def test_common_eui48_forms_emit_same_bytes(self, value):
        candidate = only_candidate(MacSpec.parse(value))

        assert candidate.term == BytesTerm(b"\x00\x11\x22\xaa\xbb\xff")
        assert candidate.meaning.type_id == "mac"

    @pytest.mark.parametrize(
        "value",
        [
            "00:11:22:33:44",
            "00:11:22:33:44:55:66:77",
            "00:11-22:33:44:55",
            "0011.2233.445",
            "gg:11:22:33:44:55",
        ],
    )
    def test_invalid_and_eui64_forms_are_rejected(self, value):
        with pytest.raises(ValueError, match="MAC"):
            MacSpec.parse(value)


class TestNetworkMagicIntegration:
    def test_bare_ipv4_keeps_packed_and_text_interpretations(self):
        candidates = MagicSpec.parse("192.0.2.42")

        assert any(
            candidate.meaning.type_id == "ipv4"
            and candidate.term == BytesTerm(b"\xc0\x00\x02\x2a")
            for candidate in candidates
        )
        assert any(isinstance(candidate.term, TextTerm) for candidate in candidates)

    def test_bare_mac_is_detected(self):
        candidates = MagicSpec.parse("00:11:22:33:44:55")

        assert any(candidate.meaning.type_id == "mac" for candidate in candidates)

    def test_network_category_is_registered(self):
        assert PatternCategory.network
        assert IPv4Spec.rank < 5
        assert IPv6Spec.rank < 5
        assert MacSpec.rank < 5

    def test_explicit_ipv6_locator_emits_one_raw_pattern(self):
        patterns = PatternLocator.from_string("2001:db8::1,ipv6").to_pattern()

        assert len(patterns) == 1
        assert patterns[0].data == ipaddress.IPv6Address("2001:db8::1").packed
        assert patterns[0].meanings[0].display() == "IPv6"
