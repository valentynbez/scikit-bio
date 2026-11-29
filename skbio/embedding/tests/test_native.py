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
import pandas as pd

from skbio import DNA, RNA, Protein
from skbio.sequence import SubstitutionMatrix
from skbio.embedding import (
    ProteinEmbedding,
    ProteinVector,
    SequenceEmbedding,
    SequenceVector,
    embed_vec_knn,
    embed_vec_to_distances,
    kmer_vector,
    onehot_embedding,
    scale_embedding,
    substitution_embedding,
)


AA = sorted(Protein.canonical_chars)


class OnehotEmbeddingTests(TestCase):
    def test_protein(self):
        emb = onehot_embedding(Protein("MKB-X*"))
        self.assertIs(type(emb), ProteinEmbedding)
        self.assertEqual(emb.sequence, "MKB-X*")
        self.assertTupleEqual(emb.embedding.shape, (6, 20))
        exp = np.zeros((6, 20))
        exp[0, AA.index("M")] = 1
        exp[1, AA.index("K")] = 1
        exp[2, [AA.index("D"), AA.index("N")]] = 0.5
        # X covers all 20 canonical amino acids (O and U are not canonical);
        # gap and stop rows stay zero.
        exp[4] = 1 / 20
        npt.assert_allclose(emb.embedding, exp)
        # composes with pooling
        npt.assert_allclose(emb.pool().vector, exp.mean(axis=0))

    def test_dna(self):
        emb = onehot_embedding(DNA("ACGTN"))
        self.assertIs(type(emb), SequenceEmbedding)
        npt.assert_array_equal(emb.embedding[:4], np.eye(4))
        npt.assert_allclose(emb.embedding[4], 0.25)

    def test_cached_table_is_read_only(self):
        emb = onehot_embedding(DNA("AC"))
        emb.embedding[0, 0] = 5  # result is a copy, not a view of the table
        npt.assert_array_equal(onehot_embedding(DNA("AC")).embedding[0], [1, 0, 0, 0])

    def test_type_error(self):
        with self.assertRaisesRegex(TypeError, "GrammaredSequence"):
            onehot_embedding("MKV")


class SubstitutionEmbeddingTests(TestCase):
    def test_blosum62(self):
        mat = SubstitutionMatrix.by_name("BLOSUM62")
        emb = substitution_embedding(Protein("MKVX*"))
        self.assertIs(type(emb), ProteinEmbedding)
        self.assertTupleEqual(emb.embedding.shape, (5, 24))
        exp = np.array([[mat[c, d] for d in mat.alphabet] for c in "MKVX*"])
        npt.assert_array_equal(emb.embedding, exp)
        self.assertEqual(emb.embedding.dtype, np.float64)

    def test_matrix_object_and_dna(self):
        mat = SubstitutionMatrix.by_name("NUC.4.4")
        for matrix in (mat, "NUC.4.4"):
            emb = substitution_embedding(DNA("ACGTN"), matrix=matrix)
            self.assertIs(type(emb), SequenceEmbedding)
            npt.assert_array_equal(emb.embedding[0], mat.scores[0])

    def test_missing_characters(self):
        # BLOSUM62 has no U (selenocysteine) or J.
        with self.assertRaisesRegex(ValueError, r"\['J', 'U'\]"):
            substitution_embedding(Protein("MUJU"))

    def test_type_error(self):
        with self.assertRaisesRegex(TypeError, "GrammaredSequence"):
            substitution_embedding("MKV")


class KmerVectorTests(TestCase):
    def test_matches_kmer_frequencies(self):
        seq = Protein("MKVLAAGMKVLWYY")
        kmers = ["".join(p) for p in np.array(np.meshgrid(AA, AA, indexing="ij"))
                 .reshape(2, -1).T]
        for overlap in (True, False):
            for relative in (True, False):
                vec = kmer_vector(seq, k=2, overlap=overlap, relative=relative)
                self.assertIs(type(vec), ProteinVector)
                self.assertEqual(vec.sequence, str(seq))
                freqs = seq.kmer_frequencies(2, overlap=overlap, relative=relative)
                exp = np.array([freqs.get(km, 0) for km in kmers], dtype=float)
                npt.assert_allclose(vec.vector, exp)

    def test_noncanonical_omitted(self):
        vec = kmer_vector(DNA("AC-GNT"), k=2, relative=False)
        self.assertIs(type(vec), SequenceVector)
        exp = np.zeros(16)
        exp[0 * 4 + 1] = 1  # AC; C-, -G, GN and NT contain non-canonical characters
        npt.assert_array_equal(vec.vector, exp)
        npt.assert_allclose(kmer_vector(DNA("AC-GNT"), k=2).vector, exp)

    def test_short_and_empty(self):
        for seq in ("A", "NN"):
            vec = kmer_vector(DNA(seq), k=2)
            npt.assert_array_equal(vec.vector, np.zeros(16))

    def test_k3_dimension(self):
        self.assertEqual(kmer_vector(Protein("MKVL"), k=3).vector.size, 8000)
        self.assertEqual(kmer_vector(DNA("ACGTA"), k=3).vector.sum(), 1)

    def test_bad_k(self):
        for k in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                kmer_vector(DNA("ACGT"), k=k)

    def test_composes_with_distances_and_knn(self):
        seqs = [Protein(s) for s in ("MKVLAA", "MKVLAG", "WYWYWY")]
        vecs = [kmer_vector(s) for s in seqs]
        dm = embed_vec_to_distances(vecs)
        self.assertLess(dm["MKVLAA", "MKVLAG"], dm["MKVLAA", "WYWYWY"])
        ids, _ = embed_vec_knn(vecs[:1], vecs[1:], k=1)
        npt.assert_array_equal(ids, [["MKVLAG"]])


class ScaleEmbeddingTests(TestCase):
    def test_protein_frame(self):
        scale = pd.DataFrame({"f1": [1.0, 2.0], "f2": [-1.0, 0.0]}, index=["A", "K"])
        emb = scale_embedding(Protein("KAK"), scale)
        self.assertIs(type(emb), ProteinEmbedding)
        self.assertEqual(emb.sequence, "KAK")
        npt.assert_array_equal(emb.embedding, [[2, 0], [1, -1], [2, 0]])
        # pooling gives the per-sequence descriptor: the mean over residues
        npt.assert_allclose(emb.pool().vector, [5 / 3, -1 / 3])

    def test_single_value_scale(self):
        emb = scale_embedding(Protein("ACA"), {"A": 1, "C": 3})
        self.assertIs(type(emb), ProteinEmbedding)
        npt.assert_array_equal(emb.embedding, [[1], [3], [1]])

    def test_nucleotides_rejected(self):
        for seq in (DNA("ACA"), RNA("ACA")):
            with self.assertRaisesRegex(TypeError, "must be a Protein"):
                scale_embedding(seq, {"A": 1, "C": 3})

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, r"\['W'\]"):
            scale_embedding(Protein("AW"), {"A": 1})
        with self.assertRaisesRegex(TypeError, "must be a Protein"):
            scale_embedding("AW", {"A": 1})


if __name__ == "__main__":
    main()
