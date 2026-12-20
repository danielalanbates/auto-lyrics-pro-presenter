"""The session and the ProPresenter client, against a stand-in for ProPresenter's API."""
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

import synth
from autolyrics.engine import Session
from autolyrics.propresenter import ProPresenter, ProPresenterError

V = synth.vocab()


class FakeModel:
    """Stands in for the speech model: frames were made ahead of time."""
    streaming = False
    vocab = V


class FakePP(BaseHTTPRequestHandler):
    state = {"index": 0, "triggers": [], "delay": 0.0}

    def log_message(self, *a):
        pass

    def _send(self, code, body=None):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        data = json.dumps(body).encode() if body is not None else b""
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        st = FakePP.state
        path = self.path
        if path == "/version":
            return self._send(200, {"host_description": "Fake ProPresenter", "api_version": "v1"})
        if path == "/v1/libraries":
            return self._send(200, [{"uuid": "LIB", "name": "Default", "index": 0}])
        if path == "/v1/library/LIB":
            return self._send(200, {"items": [{"uuid": "P1", "name": "Song - [ Arr ]", "index": 0}]})
        if path == "/v1/presentation/slide_index":
            return self._send(200, {"presentation_index": {
                "index": st["index"], "presentation_id": {"uuid": "P1", "name": "Song"}}})
        if path == "/v1/presentation/P1":
            groups = [{"uuid": "G1", "name": "Verse", "slides": [
                {"enabled": True, "text": "amazing grace\nhow sweet"}]},
                {"uuid": "G2", "name": "Chorus", "slides": [
                    {"enabled": True, "text": "my chains are gone"},
                    {"enabled": True, "text": "i have been set free"}]}]
            return self._send(200, {"presentation": {
                "id": {"uuid": "P1", "name": "Song"}, "groups": groups,
                "current_arrangement": "A1",
                "arrangements": [{"id": {"uuid": "A1", "name": "Arr"},
                                  "groups": ["G1", "G2", "G2"]}]}})
        if path.startswith("/v1/presentation/P1/") and path.endswith("/trigger"):
            idx = int(path.split("/")[-2])
            st["triggers"].append(idx)
            time.sleep(st["delay"])
            st["index"] = idx
            return self._send(204)
        self._send(404, {})


class Stub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), FakePP)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        FakePP.state.update(index=0, triggers=[], delay=0.0)
        self.pp = ProPresenter(port=self.port, timeout=2.0)


class Client(Stub):
    def test_connects(self):
        self.assertIn("Fake", self.pp.connect())

    def test_not_running_is_a_clear_error(self):
        pp = ProPresenter(port=1, timeout=0.3)
        with self.assertRaises(ProPresenterError) as e:
            pp.connect()
        self.assertIn("Enable Network", str(e.exception))

    def test_song_follows_the_arrangement(self):
        song = self.pp.song("P1")
        self.assertEqual([s.section for s in song.slides], ["Verse", "Chorus", "Chorus", "Chorus", "Chorus"])
        self.assertEqual([s.pp_index for s in song.slides], [0, 1, 2, 3, 4])
        self.assertEqual(song.name, "Song")

    def test_live_and_trigger_and_wait(self):
        self.pp.trigger("P1", 3)
        self.assertEqual(self.pp.live().index, 3)
        self.assertIsNotNone(self.pp.wait_for("P1", 3, timeout=1.0))
        self.assertIsNone(self.pp.wait_for("P1", 4, timeout=0.2))


class SessionDrivesPP(Stub):
    def test_changes_become_triggers(self):
        song = self.pp.song("P1")
        for s, name in zip(song.slides, ["Verse", "Chorus", "Chorus", "Chorus", "Chorus"]):
            s.section = name
        texts = [s.text for s in song.slides]
        sess = Session(song, FakeModel(), self.pp)
        sess.start(0)
        # drive the follower with prepared frames instead of audio
        frames = np.concatenate([np.concatenate([synth.sing(V, t), synth.blank_frames(V, 12)]) for t in texts[:3]])
        for now, fin, prov in synth.hops(frames):
            for c in sess.follower.update(now, fin, prov):
                sess._send(c)
        self.assertEqual(FakePP.state["triggers"][:2], [1, 2])
        self.assertEqual(self.pp.live().index, FakePP.state["triggers"][-1])

    def test_operator_click_is_not_fought(self):
        song = self.pp.song("P1")
        sess = Session(song, FakeModel(), self.pp)
        sess.start(0)
        sess.resync(3)
        self.assertEqual(sess.shown, 3)
        self.assertEqual(FakePP.state["triggers"], [])      # we never trigger in response


if __name__ == "__main__":
    unittest.main()
