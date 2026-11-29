# ----------------------------------------------------------------------------
# Copyright (c) 2013--, scikit-bio development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE.txt, distributed with this software.
# ----------------------------------------------------------------------------

from unittest import TestCase, main

import numpy as np
import numpy.testing as npt

from skbio.alignment import PairAlignPath
from skbio import Protein
from skbio.alignment import pair_align
from skbio.sequence import SubstitutionMatrix
from skbio.embedding import ProteinEmbedding, embed_align, embed_pair_align
from skbio.embedding._align import (
    _border_stops,
    _dp_align,
    _score_matrix,
    _trailing_mean,
)


# Random vectors in 64 dimensions are nearly orthogonal (cosine ~ 0), so shared
# rows are the only similar residues.
def _rand(rng, n):
    return rng.normal(size=(n, 64))


class EmbedAlignTests(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.shared = _rand(self.rng, 40)

    def coords(self, hits):
        return hits[["start1", "stop1", "start2", "stop2"]].values.tolist()

    def test_shared_region(self):
        emb1 = np.vstack([_rand(self.rng, 30), self.shared])
        emb2 = np.vstack([self.shared, _rand(self.rng, 50)])
        obs = embed_align(
            ProteinEmbedding(emb1, "A" * 70), ProteinEmbedding(emb2, "A" * 90)
        )
        self.assertListEqual(
            list(obs.columns),
            ["score", "length", "start1", "stop1", "start2", "stop2", "path"],
        )
        # reported once, not once per traced path
        self.assertEqual(len(obs), 1)
        self.assertListEqual(self.coords(obs), [[30, 70, 0, 40]])
        self.assertAlmostEqual(obs.score[0], 1.0, places=5)
        self.assertEqual(obs.length[0], 40)
        self.assertIsInstance(obs.path[0], PairAlignPath)
        self.assertEqual(obs.path[0].to_cigar(), "40M")
        npt.assert_array_equal(obs.path[0].ranges, [[30, 70], [0, 40]])

    def test_self(self):
        emb = _rand(self.rng, 60)
        obs = embed_align(emb, emb)
        self.assertListEqual(self.coords(obs), [[0, 60, 0, 60]])

    def test_insertion(self):
        emb1 = np.vstack([_rand(self.rng, 30), self.shared])
        emb2 = np.vstack([self.shared[:20], _rand(self.rng, 3), self.shared[20:]])
        obs = embed_align(emb1, emb2)
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs.path[0].to_cigar(), "20M3I20M")
        self.assertListEqual(self.coords(obs), [[30, 70, 0, 43]])
        # score covers aligned pairs only, not gaps
        self.assertAlmostEqual(obs.score[0], 1.0, places=5)

    def test_two_regions(self):
        d1, d2 = _rand(self.rng, 30), _rand(self.rng, 30)
        emb1 = np.vstack([d1, _rand(self.rng, 20), d2])
        emb2 = np.vstack([d2, _rand(self.rng, 40), d1])
        obs = embed_align(emb1, emb2)
        self.assertCountEqual(self.coords(obs), [[0, 30, 70, 100], [50, 80, 0, 30]])
        obs = embed_align(emb1, emb2, enhance=True, threshold=2)
        self.assertCountEqual(self.coords(obs), [[0, 30, 70, 100], [50, 80, 0, 30]])
        self.assertTrue((obs.score > 1).all())  # z-scores

    def test_unrelated_and_short(self):
        obs = embed_align(_rand(self.rng, 60), _rand(self.rng, 80))
        self.assertEqual(len(obs), 0)
        self.assertIn("path", obs.columns)
        # shared region shorter than min_len
        emb1 = np.vstack([_rand(self.rng, 30), self.shared[:20]])
        emb2 = np.vstack([self.shared[:20], _rand(self.rng, 30)])
        self.assertEqual(len(embed_align(emb1, emb2)), 0)
        self.assertEqual(len(embed_align(emb1, emb2, min_len=15, window=10)), 1)

    def test_interior_regions_reported_once(self):
        # Two shared regions away from both ends. Paths traced back from
        # neighboring border cells yield copies of each alignment that share its
        # start; each region must be reported once.
        d1, d2 = _rand(self.rng, 40), _rand(self.rng, 40)
        emb1 = np.vstack(
            [_rand(self.rng, 60), d1, _rand(self.rng, 60), d2, _rand(self.rng, 60)]
        )
        emb2 = np.vstack(
            [_rand(self.rng, 80), d2, _rand(self.rng, 50), d1, _rand(self.rng, 70)]
        )
        exp = np.array([[60, 100, 170, 210], [160, 200, 80, 120]])
        for kwargs in ({}, {"enhance": True, "threshold": 2}):
            obs = np.array(sorted(self.coords(embed_align(emb1, emb2, **kwargs))))
            self.assertEqual(len(obs), 2)
            # the trailing moving average shifts boundaries by a few residues
            self.assertLessEqual(np.abs(obs - exp).max(), 3)

    def test_float16(self):
        emb = _rand(self.rng, 40).astype(np.float16)
        self.assertListEqual(self.coords(embed_align(emb, emb)), [[0, 40, 0, 40]])

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "per-residue"):
            embed_align(np.zeros(5), np.zeros((5, 5)))
        with self.assertRaisesRegex(ValueError, "differ in dimension: 4 and 5"):
            embed_align(np.ones((5, 4)), np.ones((5, 5)))

    def test_border_stops(self):
        H = np.arange(20, dtype=float).reshape(4, 5)  # m = 3, n = 4
        # last column from row `cutoff` down, then last row leftwards
        self.assertListEqual(
            [(int(i), int(j)) for i, j in _border_stops(H, 1, 1)],
            [(1, 4), (2, 4), (3, 4), (3, 3), (3, 2), (3, 1)],
        )
        # best of each pair of cells
        self.assertListEqual(
            [(int(i), int(j)) for i, j in _border_stops(H, 1, 2)],
            [(2, 4), (3, 4), (3, 2)],
        )

    def test_trailing_mean(self):
        vals = np.array([1.0, 3, 5, -1, 7])
        npt.assert_allclose(_trailing_mean(vals, 2), [2, 2, 4, 2, 3])
        npt.assert_allclose(_trailing_mean(vals, 9), [3, 3, 3, 3, 3])


class DPAlignTests(TestCase):
    def test_matches_pair_align(self):
        # With BLOSUM62 scores as the score matrix, the result must equal
        # pair_align's: the same fill and traceback are reused.
        mat = SubstitutionMatrix.by_name("BLOSUM62")
        seqs = [("MKVLAAGHWEEKLAP", "MKILAGHWDEKAP"), ("ACDEFGHIK", "WWACDEGHIKWW")]
        settings = [
            ("global", 2.0, False),
            ("global", (10.0, 1.0), False),
            ("global", (10.0, 1.0), True),
            ("local", 3.0, False),
            ("local", (10.0, 1.0), False),
        ]
        for s1, s2 in seqs:
            idx = [mat.alphabet.index(c) for c in s2]
            S = np.array(
                [[mat.scores[mat.alphabet.index(a), j] for j in idx] for a in s1]
            )
            for mode, gap, free in settings:
                exp = pair_align(
                    Protein(s1),
                    Protein(s2),
                    mode=mode,
                    sub_score=mat,
                    gap_cost=gap,
                    free_ends=free,
                )
                obs = _dp_align(S, mode == "local", gap, free)
                self.assertAlmostEqual(obs.score, exp.score, places=4)
                self.assertEqual(obs.paths[0].to_cigar(), exp.paths[0].to_cigar())
                npt.assert_array_equal(obs.paths[0].ranges, exp.paths[0].ranges)

    def test_local_no_positive_score(self):
        obs = _dp_align(-np.ones((3, 4)), True, 1.0, False)
        self.assertEqual(obs.score, 0)
        self.assertListEqual(obs.paths, [])


class EmbedPairAlignTests(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.X = _rand(self.rng, 6).astype(np.float32)
        self.Y = _rand(self.rng, 5).astype(np.float32)

    def test_score_matrices(self):
        X, Y = self.X.astype(float), self.Y.astype(float)
        cos = (X / np.linalg.norm(X, axis=1, keepdims=True)) @ (
            Y / np.linalg.norm(Y, axis=1, keepdims=True)
        ).T
        npt.assert_allclose(
            _score_matrix(self.X, self.Y, "peba", "local"), 10 * cos, rtol=1e-5
        )
        npt.assert_allclose(
            _score_matrix(self.X, self.Y, "escore", "global"), cos, rtol=1e-5
        )
        # EBA: exp(-Euclidean), then the mean of row and column z-scores
        # (population standard deviation), as in Pantolini et al. Eqs. 1-5
        sm = np.exp(-np.sqrt(((X[:, None] - Y[None]) ** 2).sum(-1)))
        zr = (sm - sm.mean(1, keepdims=True)) / sm.std(1, keepdims=True)
        zc = (sm - sm.mean(0, keepdims=True)) / sm.std(0, keepdims=True)
        exp = (zr + zc) / 2
        npt.assert_allclose(
            _score_matrix(self.X, self.Y, "eba", "global"), exp, rtol=1e-4, atol=1e-5
        )
        npt.assert_allclose(
            _score_matrix(self.X, self.Y, "eba", "local"), exp - 2, rtol=1e-4, atol=1e-5
        )

    def test_defaults(self):
        # each method with its defaults equals _dp_align with the documented ones
        cases = [
            ("peba", "local", True, (10.0, 1.0), False),
            ("peba", "global", False, (10.0, 1.0), False),
            ("escore", "global", False, (0.24, 0.01), True),
            ("escore", "local", True, (0.9, 0.1), False),
            ("eba", "global", False, 0.0, True),
            ("eba", "local", True, 2.0, False),
        ]
        for method, mode, local, gap, free in cases:
            S = _score_matrix(self.X, self.Y, method, mode)
            exp = _dp_align(S, local, gap, free)
            kwargs = (
                {}
                if mode == ("local" if method == "peba" else "global")
                else {"mode": mode}
            )
            obs = embed_pair_align(self.X, self.Y, method, **kwargs)
            self.assertAlmostEqual(obs.score, exp.score, places=5)

    def test_default_method_is_eba(self):
        exp = embed_pair_align(self.X, self.Y, "eba")
        obs = embed_pair_align(self.X, self.Y)
        self.assertEqual(obs.score, exp.score)

    def test_overrides(self):
        S = _score_matrix(self.X, self.Y, "escore", "global")
        exp = _dp_align(S, False, 5.0, False)
        obs = embed_pair_align(self.X, self.Y, "escore", gap_cost=5.0, free_ends=False)
        self.assertAlmostEqual(obs.score, exp.score, places=5)

    def test_shared_region_with_insertion(self):
        shared = _rand(self.rng, 30)
        emb1 = np.vstack([_rand(self.rng, 10), shared])
        emb2 = np.vstack([shared[:15], _rand(self.rng, 3), shared[15:]])
        exp_ranges = [[10, 40], [0, 33]]
        for method in ("peba", "escore", "eba"):
            for mode in ("global", "local"):
                res = embed_pair_align(
                    ProteinEmbedding(emb1, "A" * 40),
                    ProteinEmbedding(emb2, "A" * 33),
                    method,
                    mode=mode,
                )
                path = res.paths[0]
                if mode == "local":
                    self.assertEqual(path.to_cigar(), "15M3I15M", method)
                    npt.assert_array_equal(path.ranges, exp_ranges)
                else:
                    # every shared residue is matched to its copy
                    idx = path.to_indices(gap="del")
                    pairs = {tuple(p) for p in idx.T}
                    exp = {(10 + k, k if k < 15 else k + 3) for k in range(30)}
                    self.assertTrue(exp <= pairs, (method, mode))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "Unknown method"):
            embed_pair_align(self.X, self.Y, "blast")
        with self.assertRaisesRegex(ValueError, "Unknown mode"):
            embed_pair_align(self.X, self.Y, "eba", mode="semi")
        with self.assertRaisesRegex(ValueError, "differ in dimension"):
            embed_pair_align(np.ones((3, 4)), np.ones((3, 5)), "eba")
        with self.assertRaisesRegex(ValueError, "per-residue"):
            embed_pair_align(np.ones(4), np.ones((3, 4)), "eba")


if __name__ == "__main__":
    main()
