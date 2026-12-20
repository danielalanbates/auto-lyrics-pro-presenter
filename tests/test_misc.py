import tempfile
import unittest
from pathlib import Path

import numpy as np

import synth
from autolyrics import deck
from autolyrics.audio import FileSource, StreamResampler
from autolyrics.timing import GapModel


class Gaps(unittest.TestCase):
    def test_learns_per_section_pair_not_per_slide(self):
        with tempfile.TemporaryDirectory() as d:
            g = GapModel(Path(d) / "gaps.json")
            for x in (2.0, 2.2, 1.8):
                g.observe("Song", "Chorus", "Bridge 2", x)
            self.assertAlmostEqual(g.expected("Song", "Chorus", "Bridge 2"), 2.0)
            self.assertIsNone(g.expected("Song", "Verse 1", "Chorus"))
            self.assertAlmostEqual(GapModel(Path(d) / "gaps.json").expected("Song", "Chorus", "Bridge 2"), 2.0)

    def test_operator_value_wins(self):
        with tempfile.TemporaryDirectory() as d:
            g = GapModel(Path(d) / "g.json")
            g.observe("S", "A", "B", 5.0)
            g.set("S", "A", "B", 2.0)
            self.assertEqual(g.expected("S", "A", "B"), 2.0)
            g.set("S", "A", "B", None)
            self.assertEqual(g.expected("S", "A", "B"), 5.0)


class Decks(unittest.TestCase):
    def test_round_trip_and_arrangement(self):
        sections = [("Verse 1", ["amazing grace\nhow sweet"]), ("Chorus", ["my chains\nare gone", "set free"])]
        p = deck.build("T", sections, ["Verse 1", "Chorus", "Chorus"])
        self.assertEqual(len(p.cues), 3)
        self.assertEqual(len(p.arrangements[0].group_identifiers), 3)
        again = type(p)()
        again.ParseFromString(p.SerializeToString())
        self.assertEqual(again.name, "T")

    def test_sections_of_repeated_chorus(self):
        s = synth.song("a b", "c d", "e f", "c d", "g h", "c d", "e f", "c d",
                       sections=["V", "C", "C2", "C", "V2", "C", "C2", "C"])
        sections, arrangement = deck.sections_of(s)
        flat = [x for name in arrangement for x in dict(sections)[name]]
        self.assertEqual(flat, [x.text for x in s.slides])

    def test_name_changes_with_arrangement(self):
        a = deck.deck_name("T", [("V", ["x"])], ["V"])
        b = deck.deck_name("T", [("V", ["x"])], ["V", "V"])
        self.assertNotEqual(a, b)

    def test_lyric_sheet(self):
        name, sections, arr = deck.build_from_sheet("T", "[Verse]\none\ntwo\n\nthree\n\n[Chorus]\nsing\n\n[Chorus]\n")
        self.assertEqual(arr, ["Verse", "Chorus", "Chorus"])
        self.assertEqual(dict(sections)["Verse"], ["one\ntwo", "three"])


class Audio(unittest.TestCase):
    def test_resampler_has_no_seams(self):
        for rate in (44100, 48000):
            t = np.arange(rate * 2) / rate
            x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            r = StreamResampler(rate)
            out = np.concatenate([r.push(x[i:i + 1234]) for i in range(0, len(x), 1234)])
            ref = (0.5 * np.sin(2 * np.pi * 440 * np.arange(len(out)) / 16000)).astype(np.float32)
            self.assertLess(np.max(np.abs(out[400:-400] - ref[400:-400])), 0.01)

    def test_file_source_pads_and_blocks(self):
        src = FileSource(np.ones(1600, np.float32), block_s=0.05, tail_s=0.2)
        blocks = list(src.blocks())
        self.assertEqual(sum(len(b) for _, b in blocks), 1600 + 3200)
        self.assertAlmostEqual(blocks[1][0], 0.05)


if __name__ == "__main__":
    unittest.main()
