"""ProPresenter's network API (v1), as far as AutoLyrics needs it.

Everything here is the official, documented interface that ProPresenter
exposes under Settings -> Network. Nothing is injected into ProPresenter.

Copyright (c) 2026 Daniel Bates, BatesAI. All rights reserved. See LICENSE.
"""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass

import requests

from .song import Slide, Song

DEFAULT_PORT = 62595


class ProPresenterError(RuntimeError):
    pass


@dataclass
class Live:
    uuid: str
    name: str
    index: int | None           # slide index on screen, None if nothing is live


class ProPresenter:
    def __init__(self, host: str = "127.0.0.1", port: int | None = None, timeout: float = 3.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.http = requests.Session()
        self.version: str = ""

    # -- connection ------------------------------------------------------------
    def _url(self, path: str) -> str:
        return f"http://{self.host}:{self.port}/{path.lstrip('/')}"

    def _get(self, path: str, quiet: bool = False):
        try:
            r = self.http.get(self._url(path), timeout=self.timeout)
        except requests.RequestException as e:
            if quiet:
                return None
            raise ProPresenterError(f"ProPresenter is not answering: {e}") from e
        if r.status_code == 204 or not r.content:
            return {}
        if r.status_code // 100 != 2:
            if quiet:
                return None
            raise ProPresenterError(f"{path}: HTTP {r.status_code}")
        try:
            return r.json()
        except ValueError:
            return {}

    @staticmethod
    def candidate_ports() -> list[int]:
        ports: list[int] = []
        try:
            out = subprocess.run(["defaults", "read", "com.renewedvision.propresenter", "networkPort"],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
            if out.isdigit():
                ports.append(int(out))
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            out = subprocess.run(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN", "-a", "-c", "ProPresenter"],
                                 capture_output=True, text=True, timeout=8).stdout
            ports += [int(p) for p in re.findall(r":(\d+) \(LISTEN\)", out)]
        except (OSError, subprocess.SubprocessError):
            pass
        ports.append(DEFAULT_PORT)
        seen, uniq = set(), []
        for p in ports:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        return uniq

    def connect(self) -> str:
        """Find the API and return ProPresenter's version string."""
        for port in ([self.port] if self.port else self.candidate_ports()):
            self.port = port
            info = self._get("version", quiet=True)
            if info and "api_version" in info:
                self.version = info.get("host_description", "ProPresenter")
                return self.version
        self.port = None
        raise ProPresenterError(
            "ProPresenter's network API was not found. In ProPresenter open "
            "Settings > Network and turn on Enable Network.")

    # -- reading ---------------------------------------------------------------
    def live(self) -> Live | None:
        """The presentation and slide currently on screen."""
        data = self._get("v1/presentation/slide_index", quiet=True) or {}
        pi = data.get("presentation_index")
        if not pi:
            return None
        pid = pi.get("presentation_id", {})
        return Live(pid.get("uuid", ""), pid.get("name", ""), pi.get("index"))

    def focused(self) -> tuple[str, str] | None:
        data = self._get("v1/presentation/focused", quiet=True) or {}
        if data.get("uuid"):
            return data["uuid"], data.get("name", "")
        return None

    def library(self) -> list[tuple[str, str]]:
        out = []
        for lib in self._get("v1/libraries") or []:
            items = (self._get(f"v1/library/{lib['uuid']}") or {}).get("items", [])
            out += [(i["uuid"], i["name"]) for i in items]
        return out

    def song(self, uuid: str) -> Song:
        """A presentation as slides in the order ProPresenter will trigger them."""
        data = (self._get(f"v1/presentation/{uuid}") or {}).get("presentation")
        if not data:
            raise ProPresenterError(f"presentation {uuid} not found")
        groups = {g["uuid"]: g for g in data.get("groups", [])}
        order = [g["uuid"] for g in data.get("groups", [])]
        current = data.get("current_arrangement")
        for arr in data.get("arrangements", []):
            if arr["id"]["uuid"] == current and arr.get("groups"):
                order = list(arr["groups"])
        slides: list[Slide] = []
        for gid in order:
            g = groups.get(gid)
            if not g:
                continue
            for s in g.get("slides", []):
                if s.get("enabled", True):
                    slides.append(Slide(s.get("text", ""), g.get("name", "") or g.get("label", ""),
                                        len(slides)))
        return Song(data["id"]["name"], slides, uuid)

    # -- acting ----------------------------------------------------------------
    def trigger(self, uuid: str, index: int) -> None:
        try:
            r = self.http.get(self._url(f"v1/presentation/{uuid}/{index}/trigger"),
                              timeout=self.timeout)
        except requests.RequestException as e:
            raise ProPresenterError(f"trigger failed: {e}") from e
        if r.status_code // 100 != 2:
            raise ProPresenterError(f"trigger {index}: HTTP {r.status_code}")

    def wait_for(self, uuid: str, index: int, timeout: float = 3.0) -> float | None:
        """Seconds until ProPresenter reports ``index`` live, or None."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            live = self.live()
            if live and live.uuid == uuid and live.index == index:
                return time.monotonic() - t0
            time.sleep(0.02)
        return None
