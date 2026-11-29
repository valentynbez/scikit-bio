# ----------------------------------------------------------------------------
# Copyright (c) 2013--, scikit-bio development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE.txt, distributed with this software.
# ----------------------------------------------------------------------------

import unittest

import numpy as np
import numpy.testing as npt

import pandas as pd

from skbio import DNA, RNA, Protein


class TestProtein(unittest.TestCase):
    def test_alphabet(self):
        expected = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ-.*")
        self.assertIs(type(Protein.alphabet), set)
        self.assertEqual(Protein.alphabet, expected)

        Protein.alphabet.add("&")
        self.assertEqual(Protein.alphabet, expected)
        self.assertEqual(Protein('').alphabet, expected)

        with self.assertRaises(AttributeError):
            Protein('').alphabet = set("ABCD")

    # TODO: duplicate of test_definite_chars, remove when nondegenerate_chars,
    # is removed
    def test_nondegenerate_chars(self):
        exp = set("ACDEFGHIKLMNOPQRSTUVWY")
        self.assertEqual(Protein("").nondegenerate_chars, exp)
        self.assertEqual(Protein.nondegenerate_chars, exp)

    def test_definite_chars(self):
        exp = set("ACDEFGHIKLMNOPQRSTUVWY")
        self.assertEqual(Protein("").definite_chars, exp)
        self.assertEqual(Protein.definite_chars, exp)

    def test_canonical_chars(self):
        exp = set("ACDEFGHIKLMNPQRSTVWY")
        self.assertEqual(Protein("").canonical_chars, exp)
        self.assertEqual(Protein.canonical_chars, exp)

    def test_noncanonical_chars(self):
        exp = set("OU")
        self.assertEqual(Protein("").noncanonical_chars, exp)
        self.assertEqual(Protein.noncanonical_chars, exp)

    def test_wildcard_char(self):
        exp = "X"
        self.assertEqual(Protein("").wildcard_char, exp)
        self.assertEqual(Protein.wildcard_char, exp)

    def test_degenerate_map(self):
        exp = {
            'B': set(['D', 'N']), 'Z': set(['E', 'Q']), 'J': set(['I', 'L']),
            'X': set(['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M',
                      'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'Y'])
        }
        self.assertEqual(Protein("").degenerate_map, exp)
        self.assertEqual(Protein.degenerate_map, exp)

    def test_stop_chars(self):
        expected = set('*')
        self.assertIs(type(Protein.stop_chars), set)
        self.assertEqual(Protein.stop_chars, expected)

        Protein.stop_chars.add("JO")
        self.assertEqual(Protein.stop_chars, expected)
        self.assertEqual(Protein('').stop_chars, expected)

        with self.assertRaises(AttributeError):
            Protein('').stop_chars = set("^&")

    def test_stops(self):
        npt.assert_array_equal(Protein('').stops(), np.array([]))

        npt.assert_array_equal(Protein('P').stops(), np.array([False]))

        npt.assert_array_equal(Protein('PAW').stops(),
                               np.array([False, False, False]))

        npt.assert_array_equal(Protein('PAW*').stops(),
                               np.array([False, False, False, True]))

        npt.assert_array_equal(Protein('P*W*').stops(),
                               np.array([False, True, False, True]))

        npt.assert_array_equal(Protein('****').stops(),
                               np.array([True, True, True, True]))

        npt.assert_array_equal(Protein('XZB-.').stops(),
                               np.array([False, False, False, False, False]))

    def test_has_stops(self):
        self.assertFalse(Protein('').has_stops())
        self.assertFalse(Protein('P').has_stops())
        self.assertFalse(Protein('PAW').has_stops())
        self.assertTrue(Protein('PAW*').has_stops())
        self.assertTrue(Protein('P*W*').has_stops())
        self.assertTrue(Protein('****').has_stops())
        self.assertFalse(Protein('XZB-.').has_stops())

    def test_motif_n_glycosylation(self):
        seq = Protein("ACDFFACGNPSL")
        self.assertEqual(list(seq.find_motifs("N-glycosylation")), [])

        seq = Protein("ACDFNFTACGNPSL")
        self.assertEqual(list(seq.find_motifs("N-glycosylation")),
                         [slice(4, 8)])

        seq = Protein("AC-DFN-FTACGNPSL")
        self.assertEqual(list(seq.find_motifs("N-glycosylation",
                                              ignore=seq.gaps())),
                         [slice(5, 10)])

    def test_repr(self):
        # basic sanity checks for custom repr stats. more extensive testing is
        # performed on Sequence.__repr__

        obs = repr(Protein(''))
        # obtained from super()
        self.assertIn('has gaps: False', obs)
        # custom to Protein
        self.assertIn('has stops: False', obs)

        obs = repr(Protein('PAW'))
        self.assertIn('has gaps: False', obs)
        self.assertIn('has stops: False', obs)

        obs = repr(Protein('PA*W-'))
        self.assertIn('has gaps: True', obs)
        self.assertIn('has stops: True', obs)

        obs = repr(Protein('*****'))
        self.assertIn('has gaps: False', obs)
        self.assertIn('has stops: True', obs)


class TestProteinProperties(unittest.TestCase):
    def test_hydrophobic_moment(self):
        scale = {"L": 1.0, "K": -1.0, "-": 0.0}
        # equal hydrophobicities cancel at 180 degrees; alternating ones add up
        self.assertAlmostEqual(Protein("LL").hydrophobic_moment(scale, 180), 0)
        self.assertAlmostEqual(Protein("LKLK").hydrophobic_moment(scale, 180), 1)
        # at 0 degrees the moment is the absolute mean hydrophobicity
        self.assertAlmostEqual(Protein("LLK").hydrophobic_moment(scale, 0), 1 / 3)
        # 90 degrees, h = 1, 1: |1 + i| / 2
        self.assertAlmostEqual(Protein("LL").hydrophobic_moment(scale, 90),
                               np.sqrt(2) / 2)
        # gaps are positions with their own scale value
        self.assertAlmostEqual(Protein("L-L").hydrophobic_moment(scale, 90), 0)

    def test_hydrophobic_moment_window(self):
        scale = {"L": 1.0, "K": -1.0}
        seq = Protein("LLKLKLK")
        obs = seq.hydrophobic_moment(scale, angle=100, window=3)
        exp = [Protein(str(seq)[i : i + 3]).hydrophobic_moment(scale, angle=100)
               for i in range(5)]
        npt.assert_allclose(obs, exp)
        self.assertEqual(seq.hydrophobic_moment(scale, window=8).shape, (0,))
        for window in (0, 1.5, True):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                seq.hydrophobic_moment(scale, window=window)

    def test_hydrophobic_moment_errors(self):
        with self.assertRaisesRegex(ValueError, "one value per character"):
            Protein("LK").hydrophobic_moment({"L": [1, 2], "K": [0, 1]})
        with self.assertRaisesRegex(ValueError, "empty sequence"):
            Protein("").hydrophobic_moment({"L": 1})

    def test_aliphatic_index(self):
        # 25 + 2.9 * 25 + 3.9 * (25 + 25)
        self.assertAlmostEqual(Protein("AVIL").aliphatic_index(), 292.5)
        self.assertAlmostEqual(Protein("GGGG").aliphatic_index(), 0)
        # gaps and stops are not residues; degenerates are
        self.assertAlmostEqual(Protein("A-G*").aliphatic_index(), 50)
        self.assertAlmostEqual(Protein("AX").aliphatic_index(), 50)
        for seq in ("", "--*"):
            with self.assertRaisesRegex(ValueError, "without residues"):
                Protein(seq).aliphatic_index()

    def test_net_charge(self):
        pka = {"Nterm": 8.0, "Cterm": 3.0, "K": 10.0, "E": 4.0}
        # at pH = pKa a group carries half its charge
        self.assertAlmostEqual(Protein("G").net_charge({"Nterm": 8.0}, pH=8.0), 0.5)
        self.assertAlmostEqual(Protein("G").net_charge({"Cterm": 3.0}, pH=3.0), -0.5)
        # counts multiply; groups absent from the sequence add nothing
        obs = Protein("KKG").net_charge(pka, pH=10.0)
        exp = 1 / (1 + 10**2) + 2 * 0.5 - 1 / (1 + 10**-7)
        self.assertAlmostEqual(obs, exp)
        # vectorized over pH
        obs = Protein("KKG").net_charge(pka, pH=[7.0, 10.0])
        self.assertEqual(obs.shape, (2,))
        self.assertAlmostEqual(obs[1], exp)
        # side chains without a pKa, and termini of empty sequences, are uncharged
        self.assertEqual(Protein("KKG").net_charge({}), 0)
        self.assertEqual(Protein("").net_charge(pka), 0)
        self.assertEqual(Protein("--").net_charge(pka), 0)

    def test_net_charge_unknown_group(self):
        with self.assertRaisesRegex(ValueError, r"\['A', 'N-term'\]"):
            Protein("A").net_charge({"A": 4.0, "N-term": 8.0})

    def test_isoelectric_point(self):
        # two groups: pI is the mean of their pKa values
        pka = {"Nterm": 8.0, "Cterm": 3.0}
        self.assertAlmostEqual(Protein("G").isoelectric_point(pka), 5.5, places=9)
        obs = Protein("GKE").isoelectric_point({**pka, "K": 10.0, "E": 4.0})
        self.assertAlmostEqual(
            Protein("GKE").net_charge({**pka, "K": 10.0, "E": 4.0}, pH=obs), 0,
            places=9,
        )
        for seq, pk in (("G", {}), ("K", {"K": 10.0}), ("E", {"E": 4.0})):
            with self.assertRaisesRegex(ValueError, "does not change sign"):
                Protein(seq).isoelectric_point(pk)


class TestProteinScale(unittest.TestCase):
    def test_scale_types(self):
        seq = Protein("ACAG")
        exp = np.array([1.0, 2.0, 1.0, 3.0])
        for scale in ({"A": 1, "C": 2, "G": 3, "T": 4},
                      pd.Series({"A": 1.0, "C": 2.0, "G": 3.0})):
            obs = seq.scale(scale)
            self.assertEqual(obs.dtype, np.float64)
            npt.assert_array_equal(obs, exp)
        # vectors: dict of lists and DataFrame give one row per position
        vec = {"A": [1, 0], "C": [0, 1], "G": [2, 2]}
        exp = np.array([[1, 0], [0, 1], [1, 0], [2, 2]], dtype=float)
        npt.assert_array_equal(seq.scale(vec), exp)
        frame = pd.DataFrame(vec, index=["x", "y"]).T
        npt.assert_array_equal(seq.scale(frame), exp)

    def test_scale_empty_sequence(self):
        self.assertEqual(Protein("").scale({"A": 1}).shape, (0,))
        self.assertEqual(Protein("").scale({"A": [1, 2]}).shape, (0, 2))

    def test_scale_errors(self):
        seq = Protein("AC-N")
        with self.assertRaisesRegex(ValueError, r"\['-', 'N'\] are not in"):
            seq.scale({"A": 1, "C": 2})
        with self.assertRaisesRegex(ValueError, "empty"):
            seq.scale({})
        with self.assertRaisesRegex(ValueError, "single characters"):
            seq.scale({"AC": 1})
        with self.assertRaisesRegex(ValueError, "same length"):
            seq.scale({"A": [1, 2], "C": [1]})
        with self.assertRaisesRegex(ValueError, "1D vectors"):
            seq.scale({"A": [[1]], "C": [[2]]})

    def test_scale_profile(self):
        seq = Protein("ACGT")
        scale = {"A": 1.0, "C": 2.0, "G": 3.0, "T": 4.0}
        npt.assert_allclose(seq.scale_profile(scale, window=2), [1.5, 2.5, 3.5])
        npt.assert_allclose(seq.scale_profile(scale, window=1), [1, 2, 3, 4])
        npt.assert_allclose(seq.scale_profile(scale, window=4), [2.5])
        self.assertEqual(seq.scale_profile(scale, window=5).shape, (0,))
        # a scale of vectors gives one column per value
        vec = {k: [v, -v] for k, v in scale.items()}
        npt.assert_allclose(seq.scale_profile(vec, window=3), [[2, -2], [3, -3]])
        for window in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                seq.scale_profile(scale, window=window)


    def test_not_for_nucleotides(self):
        # amino acid scales and properties are not defined for DNA or RNA
        for seq in (DNA("ACGT"), RNA("ACGU")):
            for name in ("scale", "scale_profile", "hydrophobic_moment",
                         "aliphatic_index", "net_charge", "isoelectric_point"):
                self.assertFalse(hasattr(seq, name), name)

if __name__ == "__main__":
    unittest.main()
