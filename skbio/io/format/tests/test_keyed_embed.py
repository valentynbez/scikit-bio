# ----------------------------------------------------------------------------
# Copyright (c) 2013--, scikit-bio development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE.txt, distributed with this software.
# ----------------------------------------------------------------------------

import io
from unittest import TestCase, main

import h5py
import numpy as np
import numpy.testing as npt

import skbio
from skbio import Protein
from skbio.embedding import ProteinEmbedding, ProteinVector
from skbio.io.format.keyed_embed import (
    _keyed_embed_sniffer,
    _keyed_embed_to_generator,
)


def _h5(datasets, attrs=None):
    fh = io.BytesIO()
    with h5py.File(fh, "w") as f:
        for name, data in datasets.items():
            ds = f.create_dataset(name, data=data)
            for key, val in (attrs or {}).get(name, {}).items():
                ds.attrs[key] = val
    fh.seek(0)
    return fh


class SnifferTests(TestCase):
    def test_positive(self):
        fh = _h5({"P1": np.zeros(4), "P2": np.zeros((3, 4), dtype=np.float16)})
        self.assertEqual(_keyed_embed_sniffer(fh), (True, {}))

    def test_negative(self):
        self.assertEqual(_keyed_embed_sniffer(io.BytesIO(b">a\nMKV\n")), (False, {}))
        self.assertEqual(_keyed_embed_sniffer(_h5({})), (False, {}))
        self.assertEqual(_keyed_embed_sniffer(_h5({"P1": np.zeros((2, 2, 2))})),
                         (False, {}))
        self.assertEqual(_keyed_embed_sniffer(_h5({"P1": np.array([b"x"])})),
                         (False, {}))
        fh = io.BytesIO()
        with h5py.File(fh, "w") as f:
            f.create_group("grp")
        self.assertEqual(_keyed_embed_sniffer(fh), (False, {}))

    def test_embed_format_not_claimed(self):
        fh = io.BytesIO()
        ProteinVector(np.zeros(4), "MKV").write(fh, format="embed")
        fh.seek(0)
        self.assertEqual(_keyed_embed_sniffer(fh), (False, {}))
        fh.seek(0)
        self.assertEqual(skbio.io.sniff(fh)[0], "embed")


class ReaderTests(TestCase):
    def setUp(self):
        self.vec = np.array([0.1, 0.2, 0.3])
        self.res = np.arange(6, dtype=np.float32).reshape(2, 3)
        self.fh = _h5({"P2": self.res, "P1": self.vec})
        self.seqs = {"P1": "MKV", "P2": "MA"}

    def test_mapping(self):
        obs = list(skbio.read(self.fh, format="keyed_embed", sequences=self.seqs))
        # datasets in name order; type by dimensionality; dtype preserved
        self.assertIs(type(obs[0]), ProteinVector)
        self.assertEqual(str(obs[0]), "MKV")
        npt.assert_array_equal(obs[0].vector, self.vec)
        self.assertIs(type(obs[1]), ProteinEmbedding)
        self.assertEqual(obs[1].sequence, "MA")
        npt.assert_array_equal(obs[1].embedding, self.res)
        self.assertEqual(obs[1].embedding.dtype, np.float32)

    def test_sniffed_and_fasta_sequences(self):
        self.assertEqual(skbio.io.sniff(self.fh)[0], "keyed_embed")
        self.fh.seek(0)
        fasta = io.StringIO(">P1 first\nMKV\n>P2\nMA\n")
        seqs = skbio.read(fasta, format="fasta", constructor=Protein)
        obs = list(skbio.read(self.fh, format="keyed_embed", sequences=seqs))
        self.assertListEqual([str(o) for o in obs], ["MKV", "MA"])

    def test_uniprot_fasta_ids(self):
        # UniProt names datasets by accession; its FASTA IDs are sp|ACC|NAME.
        fasta = io.StringIO(">sp|P1|ONE_HUMAN first\nMKV\n>tr|P2|TWO_HUMAN\nMA\n")
        seqs = skbio.read(fasta, format="fasta", constructor=Protein)
        obs = list(skbio.read(self.fh, format="keyed_embed", sequences=seqs))
        self.assertListEqual([str(o) for o in obs], ["MKV", "MA"])
        # full IDs still match, and other pipe-separated IDs are not split
        fh = _h5({"sp|P1|ONE_HUMAN": self.vec, "a|P2|b": self.vec})
        fasta = io.StringIO(">sp|P1|ONE_HUMAN\nMKV\n>a|P2|b\nMAL\n")
        seqs = list(skbio.read(fasta, format="fasta", constructor=Protein))
        obs = list(skbio.read(fh, format="keyed_embed", sequences=seqs))
        self.assertListEqual([str(o) for o in obs], ["MAL", "MKV"])
        fh = _h5({"P2": self.vec})
        with self.assertRaisesRegex(KeyError, "'P2'"):
            list(skbio.read(fh, format="keyed_embed", sequences=seqs))

    def test_cls(self):
        class MyVector(ProteinVector):
            pass

        fh = _h5({"P1": self.vec})
        obs = list(_keyed_embed_to_generator(fh, cls=MyVector,
                                             sequences={"P1": "MKV"}))
        self.assertIs(type(obs[0]), MyVector)

    def test_original_id(self):
        fh = _h5({"h1": self.vec, "h2": self.vec},
                 attrs={"h1": {"original_id": "P1"}, "h2": {"original_id": b"P2"}})
        obs = list(_keyed_embed_to_generator(fh, sequences={"P1": "MKV", "P2": "MA"}))
        self.assertListEqual([str(o) for o in obs], ["MKV", "MA"])

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "requires `sequences`"):
            list(_keyed_embed_to_generator(self.fh))
        with self.assertRaisesRegex(KeyError, "'P2'"):
            list(_keyed_embed_to_generator(self.fh, sequences={"P1": "MKV"}))
        # per-residue length must match the sequence
        with self.assertRaisesRegex(ValueError, "same length"):
            list(_keyed_embed_to_generator(self.fh,
                                           sequences={"P1": "MKV", "P2": "MAL"}))


if __name__ == "__main__":
    main()
