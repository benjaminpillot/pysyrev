"""
Tests for pysyrev.core.report.live — the served report and its settings.

Fast: the section rebuilders are stand-ins, except for the actors section,
which is rebuilt for real from the test dataset.
"""

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pysyrev.core.config import (ActorsSectionConfig, BibNetworkSectionConfig,
                                 FrontierPapersSectionConfig, PaperSelectionConfig,
                                 SleepingBeautiesSectionConfig)
from pysyrev.core.report import live as live_mod
from pysyrev.core.report.live import CONTROLS, LiveReport, _apply


def _section(key, text):
    return {"title": f"1. {key}", "key": key, "blocks": [
        {"type": "subsection", "title": text, "blocks": [
            {"type": "paragraph", "text": text}]}]}


@pytest.fixture
def live():
    cfg = SimpleNamespace(actors=ActorsSectionConfig(),
                          bib_network=BibNetworkSectionConfig())
    data = {"meta": {"title": "T"},
            "sections": [{"title": "0. Static", "key": "topics", "blocks": []},
                         _section("actors", "top 15")]}
    calls = []

    def rebuild(section_cfg):
        calls.append(section_cfg)
        return _section("actors", f"top {section_cfg.top_n}")

    report = LiveReport(data, cfg, {"actors": rebuild})
    report.calls = calls
    return report


class TestControls:
    @pytest.mark.parametrize("key, cls", [("actors", ActorsSectionConfig),
                                          ("bib_network", BibNetworkSectionConfig),
                                          ("sleeping_beauties", SleepingBeautiesSectionConfig),
                                          ("paper_selection", PaperSelectionConfig),
                                          ("frontier_papers", FrontierPapersSectionConfig)])
    def test_every_control_addresses_a_real_field_with_a_valid_default(self, key, cls):
        cfg = cls()
        values = {c["path"]: live_mod._get(cfg, c["path"])
                  for g in CONTROLS[key] for c in g["controls"]}
        # The defaults pass their own controls, and come back unchanged.
        applied = _apply(cfg, key, values)
        for path, value in values.items():
            assert live_mod._get(applied, path) == value

    def test_every_control_has_a_label(self):
        for groups in CONTROLS.values():
            for c in (c for g in groups for c in g["controls"]):
                assert c.get("label"), c["path"]

    def test_options_carry_their_labels(self, live):
        sort_by = next(c for g in live.controls()["actors"] for c in g["controls"]
                       if c["path"] == "sort_by")
        assert len(sort_by["option_labels"]) == len(sort_by["options"])
        sel = next(c for g in CONTROLS["paper_selection"] for c in g["controls"]
                   if c["path"] == "selection_by")
        assert live_mod.OPTION_LABELS["composite"] == "three-axis score"
        assert "composite" in sel["options"]          # the YAML keeps the value


class TestApply:
    def test_sets_nested_fields_on_a_copy(self):
        cfg = ActorsSectionConfig()
        out = _apply(cfg, "actors", {"top_n": 3, "network.size_by": "papers"})
        assert (out.top_n, out.network.size_by) == (3, "papers")
        assert (cfg.top_n, cfg.network.size_by) == (15, "citations")

    @pytest.mark.parametrize("values, message", [
        ({"network.min_papers": 1}, "not a live setting"),
        ({"top_n": 0}, "outside"),
        ({"top_n": 2.5}, "whole number"),
        ({"top_n": "3"}, "expected a number"),
        ({"sort_by": "nope"}, "expected one of"),
        ({"levels": ["planet"]}, "expected a list"),
        ({"network.size_range": [9, 3]}, "min must be below max"),
        ({"network.size_range": [9]}, r"expected \[min, max\]"),
    ])
    def test_refuses(self, values, message):
        with pytest.raises(ValueError, match=message):
            _apply(ActorsSectionConfig(), "actors", values)

    def test_booleans(self):
        out = _apply(BibNetworkSectionConfig(), "bib_network", {"citation.main_path": False})
        assert out.citation.main_path is False
        with pytest.raises(ValueError, match="true or false"):
            _apply(BibNetworkSectionConfig(), "bib_network", {"citation.main_path": 0})

    def test_optional_numbers_take_none(self):
        cfg = PaperSelectionConfig(budget=40, max_per_topic=10)
        out = _apply(cfg, "paper_selection", {"budget": None, "max_per_topic": None})
        assert out.budget is None and out.max_per_topic is None
        # A non-optional number does not.
        with pytest.raises(ValueError, match="expected a number"):
            _apply(cfg, "paper_selection", {"min_year": None})

    @pytest.mark.parametrize("weights, message", [
        ([1, 1], "expected 3 numbers"),
        ([0, 0, 0], "cannot all be zero"),
        ([1, -1, 1], "outside"),
        ([1, "a", 1], "expected a number"),
    ])
    def test_weights(self, weights, message):
        with pytest.raises(ValueError, match=message):
            _apply(PaperSelectionConfig(), "paper_selection", {"composite.weights": weights})

    def test_weights_set_and_unset(self):
        out = _apply(PaperSelectionConfig(), "paper_selection",
                     {"composite.weights": [1, 2, 3]})
        assert out.composite.weights == [1.0, 2.0, 3.0]
        out = _apply(out, "paper_selection", {"composite.weights": None})
        assert out.composite.weights is None

    def test_the_config_still_has_the_last_word(self):
        # Each value passes its control, but max_per_topic < min_per_topic
        # is refused by PaperSelectionConfig itself.
        with pytest.raises(ValueError, match="max_per_topic"):
            _apply(PaperSelectionConfig(), "paper_selection",
                   {"min_per_topic": 5, "max_per_topic": 2})

    def test_levels_keep_the_canonical_order(self):
        out = _apply(ActorsSectionConfig(), "actors", {"levels": ["author", "country"]})
        assert out.levels == ["country", "author"]


class TestLiveReport:
    def test_only_sections_with_controls_a_rebuilder_and_a_place_are_live(self, live):
        assert live.keys == ["actors"]           # bib_network: no rebuilder, not in the page

    def test_page_carries_the_panel_and_its_state(self, live):
        page = live.page()
        assert 'id="settings"' in page and 'data-key="actors"' in page
        spec = json.loads(page.split('id="live-spec">')[1].split("</script>")[0])
        top_n = spec["controls"]["actors"][0]["controls"][1]
        assert (top_n["path"], top_n["value"], top_n["default"]) == ("top_n", 15, 15)

    def test_update_rebuilds_the_section_and_reports_the_change(self, live):
        out = live.update("actors", {"top_n": 4, "network.size_by": "papers"})
        assert "top 4" in out["html"] and "top 4" in out["subnav"]
        assert 'id="section-2-1"' in out["html"]      # the section kept its place
        assert out["yaml"] == ("topic_report:\n  sections:\n    actors:\n"
                               "      top_n: 4\n      network: {size_by: papers}\n")
        assert live.calls[-1].top_n == 4
        # The page reflects it too — a reload does not lose the settings.
        assert "top 4" in live.page() and "top 15" not in live.page()

    def test_changes_accumulate_and_undo(self, live):
        live.update("actors", {"top_n": 4})
        live.update("actors", {"sort_by": "citations"})
        assert live.changes() == {"topic_report": {"sections": {
            "actors": {"top_n": 4, "sort_by": "citations"}}}}
        live.update("actors", {"top_n": 15, "sort_by": "papers"})
        assert live.changes() == {} and live.yaml() == "# no change yet"

    def test_a_refused_setting_leaves_the_report_as_it_was(self, live):
        with pytest.raises(ValueError):
            live.update("actors", {"top_n": 0})
        assert live.calls == [] and "top 15" in live.page()

    def test_unknown_section(self, live):
        with pytest.raises(ValueError, match="no live setting"):
            live.update("topics", {})


class TestServer:
    @pytest.fixture
    def url(self, live):
        server = live.make_server(port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{server.server_address[1]}"
        server.shutdown()
        server.server_close()

    def _post(self, url, body, content_type="application/json"):
        request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": content_type})
        try:
            with urllib.request.urlopen(request) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_serves_the_page(self, url):
        with urllib.request.urlopen(url + "/") as r:
            assert r.status == 200 and b'id="settings"' in r.read()

    def test_update_round_trip(self, url):
        status, out = self._post(url + "/api/section/actors", {"top_n": 7})
        assert status == 200 and "top 7" in out["html"]

    def test_a_refused_setting_is_a_400_with_its_reason(self, url):
        status, out = self._post(url + "/api/section/actors", {"sort_by": "nope"})
        assert status == 400 and "expected one of" in out["error"]

    def test_only_json_bodies_are_accepted(self, url):
        status, _ = self._post(url + "/api/section/actors", {"top_n": 7},
                               content_type="text/plain")
        assert status == 415

    def test_a_failing_rebuild_does_not_take_the_server_down(self, url, live):
        def boom(cfg):
            raise RuntimeError("no data")

        live.rebuilders["actors"] = boom
        status, out = self._post(url + "/api/section/actors", {"top_n": 7})
        assert status == 500 and "rebuild failed" in out["error"]
        with urllib.request.urlopen(url + "/") as r:
            assert r.status == 200 and r.read()


class TestActorsRebuild:
    """The real actors section, rebuilt with other settings."""

    def test_network_is_reused_when_its_settings_do_not_change(self, monkeypatch):
        import pysyrev.core.networks as networks
        from pysyrev.core.report.sections.actors import _build_actors_section

        df = pd.read_csv(Path(__file__).parent / "data" / "bib_dataset.csv",
                         low_memory=False)
        built = []
        real = networks.build_collaboration

        def counting(*args, **kwargs):
            built.append(args[1])
            return real(*args, **kwargs)

        monkeypatch.setattr(networks, "build_collaboration", counting)
        cache = {}
        cfg = ActorsSectionConfig(levels=["country"])
        first = _build_actors_section(df, cfg, None, 1, network_cache=cache)
        again = _build_actors_section(
            df, _apply(cfg, "actors", {"top_n": 3, "network.size_by": "papers"}),
            None, 1, network_cache=cache)
        assert built == ["country"]
        assert len(first["blocks"][-1]["blocks"][0]["rows"]) > 3
        assert len(again["blocks"][-1]["blocks"][0]["rows"]) == 3

        cfg.network.min_papers = 1               # a setting the network depends on
        _build_actors_section(df, cfg, None, 1, network_cache=cache)
        assert built == ["country", "country"]


def test_a_client_hanging_up_mid_page_is_not_an_error(live, capsys):
    """A browser reloading while the page is sent must not print a traceback."""
    import socket

    server = live.make_server(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for _ in range(5):
            sock = socket.create_connection(server.server_address)
            sock.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            sock.recv(64)                         # the response has started...
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                            b"\x01\x00\x00\x00\x00\x00\x00\x00")
            sock.close()                          # ...and the client resets
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/") as r:
            assert r.status == 200 and r.read()
    finally:
        server.shutdown()
        server.server_close()
    assert "Traceback" not in capsys.readouterr().err
