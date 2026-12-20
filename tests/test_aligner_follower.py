import unittest

import numpy as np

import synth
from autolyrics.aligner import AlignerConfig
from autolyrics.follower import Follower, FollowerConfig

V = synth.vocab()
SLIDES = ["amazing grace how sweet the sound\nthat saved a wretch like me",
          "i once was lost but now am found\nwas blind but now i see",
          "twas grace that taught my heart to fear\nand grace my fears relieved"]


def run(follower, frames):
    changes = []
    for now, fin, prov in synth.hops(frames):
        changes += follower.update(now, fin, prov)
    return changes


def timeline(texts, silence=1.0):
    """Frames plus the time each slide's second-to-last word starts and its last word ends."""
    parts, marks, t = [], [], 0.0
    for text in texts:
        ws = [w for l in text.split("\n") for w in synth.words(l)]
        f = []
        starts = []
        for w in ws:
            starts.append(t + sum(len(x) for x in f) * 0.08)
            f.append(synth.sing(V, w))
        frames = np.concatenate(f)
        marks.append((starts[-2], t + len(frames) * 0.08))
        parts += [frames, synth.blank_frames(V, int(silence / 0.08))]
        t += (len(frames) + int(silence / 0.08)) * 0.08
    return np.concatenate(parts), marks


class FollowInOrder(unittest.TestCase):
    def test_advances_at_second_to_last_word(self):
        frames, marks = timeline(SLIDES)
        f = Follower(synth.song(*SLIDES), V, FollowerConfig(), AlignerConfig())
        ch = run(f, frames)
        self.assertEqual([c.slide for c in ch], [1, 2])
        for c, (pen, last_end) in zip(ch, marks):
            self.assertGreaterEqual(c.time, pen - 0.2)       # never before the word is sung
            self.assertLessEqual(c.time, last_end + 0.5)     # and not after the line is over

    def test_silence_does_not_advance(self):
        f = Follower(synth.song(*SLIDES), V)
        self.assertEqual(run(f, synth.blank_frames(V, 600)), [])

    def test_last_slide_stays(self):
        frames, _ = timeline(SLIDES)
        f = Follower(synth.song(*SLIDES), V)
        run(f, np.concatenate([frames, synth.blank_frames(V, 400)]))
        self.assertEqual(f.shown, 2)


class UnplannedChanges(unittest.TestCase):
    def test_repeat_of_the_chorus_is_followed(self):
        chorus = "my chains are gone\ni have been set free"
        verse = "through many dangers toils and snares\ni have already come"
        song = synth.song(verse, chorus, "it was grace that brought me safe thus far\nand grace will lead me home",
                          sections=["Verse 1", "Chorus", "Verse 2"])
        # the band plays verse, chorus, chorus again, then the second verse
        frames, _ = timeline([verse, chorus, chorus, song.slides[2].text])
        f = Follower(song, V, FollowerConfig(), AlignerConfig())
        ch = run(f, frames)
        # on to the chorus, on to verse 2 as the chorus ends, back to the chorus when it
        # is sung again, and on to verse 2 once more
        self.assertEqual([c.slide for c in ch], [1, 2, 1, 2])
        self.assertEqual(ch[2].reason, "jump")
        self.assertEqual(f.shown, 2)

    def test_skip_ahead_is_followed(self):
        f = Follower(synth.song(*SLIDES), V)
        frames, _ = timeline([SLIDES[2]])
        ch = run(f, frames)
        self.assertEqual(f.shown, 2)
        self.assertTrue(any(c.reason == "jump" for c in ch))

    def test_operator_click_reseeds(self):
        f = Follower(synth.song(*SLIDES), V)
        f.seed(2)
        self.assertEqual(f.shown, 2)
        frames, _ = timeline([SLIDES[2]])
        self.assertEqual(run(f, frames), [])        # already where the singing is


class SectionGaps(unittest.TestCase):
    """The next section is not needed until some time after this one ends."""

    verse = "amazing grace how sweet the sound\nthat saved a wretch like me"
    bridge = "my chains are gone\ni have been set free"

    def frames(self, gap_s):
        v = synth.song(self.verse, self.bridge, sections=["Chorus 1", "Bridge 2"])
        parts = [synth.blank_frames(V, 12), synth.sing(V, self.verse), synth.blank_frames(V, int(gap_s / 0.08)),
                 synth.sing(V, self.bridge), synth.blank_frames(V, 40)]
        starts = 12 * 0.08
        end = starts + len(parts[1]) * 0.08
        return v, np.concatenate(parts), end, end + gap_s

    def test_without_knowledge_it_goes_at_the_second_to_last_word(self):
        song, frames, end, needed = self.frames(4.0)
        f = Follower(song, V)
        ch = run(f, frames)
        self.assertLess(ch[0].time, end)               # earlier than the end of the line

    def test_a_known_gap_delays_the_slide_until_needed(self):
        import tempfile
        from pathlib import Path
        from autolyrics.timing import GapModel

        song, frames, end, needed = self.frames(4.0)
        with tempfile.TemporaryDirectory() as d:
            gaps = GapModel(Path(d) / "g.json")
            gaps.set(song.name, "Chorus 1", "Bridge 2", 4.0)
            f = Follower(song, V, FollowerConfig(delay_lead_s=0.5), gaps=gaps)
            ch = run(f, frames)
        self.assertEqual([c.slide for c in ch], [1])
        self.assertAlmostEqual(ch[0].time, needed - 0.5, delta=0.8)
        self.assertLess(ch[0].time, needed)             # in time, not late

    def test_it_is_the_sections_that_carry_the_gap_not_the_slide_numbers(self):
        import tempfile
        from pathlib import Path
        from autolyrics.timing import GapModel

        song, frames, end, needed = self.frames(4.0)
        with tempfile.TemporaryDirectory() as d:
            gaps = GapModel(Path(d) / "g.json")
            gaps.set(song.name, "Bridge 2", "Chorus 1", 4.0)    # the other way round: not this hand-off
            ch = run(Follower(song, V, gaps=gaps), frames)
        self.assertLess(ch[0].time, end)

    def test_the_transition_time_makes_it_earlier(self):
        import tempfile
        from pathlib import Path
        from autolyrics.timing import GapModel

        song, frames, end, needed = self.frames(4.0)
        times = []
        for lead in (0.0, 1.0):
            with tempfile.TemporaryDirectory() as d:
                gaps = GapModel(Path(d) / "g.json")
                gaps.set(song.name, "Chorus 1", "Bridge 2", 4.0)
                times.append(run(Follower(song, V, FollowerConfig(lead_s=lead), gaps=gaps), frames)[0].time)
        self.assertAlmostEqual(times[0] - times[1], 1.0, delta=0.4)


    def test_gaps_are_learned_from_a_performance_and_used_on_the_next(self):
        from autolyrics.timing import GapModel

        song, frames, end, needed = self.frames(4.0)
        gaps = GapModel(None)
        first = Follower(song, V, gaps=gaps)
        run(first, frames)
        self.assertEqual(first.learn(), 1)
        learned = gaps.expected(song.name, "Chorus 1", "Bridge 2")
        self.assertAlmostEqual(learned, 4.0, delta=0.6)
        second = Follower(song, V, gaps=gaps)
        ch = run(second, frames)
        self.assertEqual([c.reason for c in ch], ["held"])
        self.assertLess(ch[0].time, needed)                 # in time
        self.assertGreater(ch[0].time, needed - 2.5)        # but not seconds early

    def test_nothing_is_learned_from_a_performance_that_left_the_plan(self):
        from autolyrics.timing import GapModel

        song = synth.song(self.verse, self.bridge, "twas grace that taught my heart to fear\nand grace my fears relieved",
                          sections=["Chorus 1", "Bridge 2", "Verse 3"])
        frames, _ = timeline([song.slides[2].text])         # the band goes straight to the last section
        gaps = GapModel(None)
        f = Follower(song, V, gaps=gaps)
        run(f, frames)
        self.assertEqual(f.learn(), 0)


class Aligner(unittest.TestCase):
    def test_belief_tracks_the_singing(self):
        f = Follower(synth.song(*SLIDES), V)
        frames, _ = timeline(SLIDES[:1], silence=0.0)
        for now, fin, prov in synth.hops(frames[: int(len(frames) * 0.5)]):
            f.update(now, fin, prov)
        word = f.current_word()
        self.assertTrue(3 <= word <= 8, word)


if __name__ == "__main__":
    unittest.main()
