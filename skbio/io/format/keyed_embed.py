r"""Keyed embedding format (:mod:`skbio.io.format.keyed_embed`).
==============================================================

.. currentmodule:: skbio.io.format.keyed_embed

This module provides support for reading HDF5 files that store one embedding per
object as a separate dataset, keyed by the object's identifier. This is the layout
of the precomputed protein language model (ProtT5) embeddings distributed by
`UniProt <https://www.uniprot.org/help/embeddings>`_, and of files written by
tools such as `bio_embeddings <https://github.com/sacdallago/bio_embeddings>`_.

.. versionadded:: 0.7.5

Format Support
--------------
**Has Sniffer: Yes**

+------+------+---------------------------------------------------------------+
|Reader|Writer|                          Object Class                         |
+======+======+===============================================================+
|Yes   |No    |generator of :mod:`skbio.embedding.ProteinVector` or           |
|      |      |:mod:`skbio.embedding.ProteinEmbedding` objects                |
+------+------+---------------------------------------------------------------+

Format Specification
--------------------
The format is an HDF5 file whose root contains one dataset per object:

  - The dataset name is the object's identifier (e.g., a UniProt accession).
  - A 1D dataset of shape ``(dim,)`` is a per-protein embedding, read as a
    :class:`~skbio.embedding.ProteinVector`.
  - A 2D dataset of shape ``(length, dim)`` is a per-residue embedding, read as a
    :class:`~skbio.embedding.ProteinEmbedding`.
  - If a dataset has an ``original_id`` attribute, as written by bio_embeddings
    when it renames sequences, that attribute is used as the identifier instead
    of the dataset name.

Datasets are read in the order of their names. The data type of each dataset is
preserved (e.g., ``float16``).

These files store identifiers but not sequences, whereas scikit-bio embedding
objects are identified by their sequences. Therefore the sequences must be
supplied when reading, through the ``sequences`` parameter. It can be a mapping
of identifiers to sequences, or an iterable of :class:`~skbio.sequence.Protein`
objects whose ``metadata["id"]`` holds the identifiers, such as those read from a
FASTA file. UniProt FASTA identifiers of the form ``sp|P0DTC2|SPIKE_SARS2`` (or
``tr|...``) also match their accession (``P0DTC2``), which is how UniProt names the
datasets of its embedding files.

Format Parameters
-----------------
sequences : dict or iterable of Protein
    Sequences of the embedded objects, by identifier. Required.

Examples
--------
Write a small file with h5py, in the layout UniProt uses:

>>> import io
>>> import h5py
>>> import numpy as np
>>> import skbio
>>> fh = io.BytesIO()
>>> with h5py.File(fh, "w") as f:
...     _ = f.create_dataset("P01", data=np.array([0.1, 0.2, 0.3]))
...     _ = f.create_dataset("P02", data=np.array([0.4, 0.5, 0.6]))

Read it, joining the sequences by identifier:

>>> seqs = {"P01": "MKV", "P02": "MAL"}
>>> vecs = list(skbio.read(fh, format="keyed_embed", sequences=seqs))
>>> [str(v) for v in vecs]
['MKV', 'MAL']
>>> vecs[0].vector
array([0.1, 0.2, 0.3])

"""

# ----------------------------------------------------------------------------
# Copyright (c) 2013--, scikit-bio development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE.txt, distributed with this software.
# ----------------------------------------------------------------------------

from collections.abc import Mapping
from itertools import islice

import h5py
import numpy as np

from skbio.io import create_format
from skbio.embedding._protein import ProteinEmbedding, ProteinVector


keyed_embed = create_format("keyed_embed", encoding="binary")

_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


@keyed_embed.sniffer()
def _keyed_embed_sniffer(fh):
    if fh.peek(8)[:8] != _HDF5_MAGIC:
        return False, {}
    with h5py.File(fh, "r") as f:
        # skbio's own `embed` format keeps all objects in shared datasets.
        if "idptr" in f or not len(f):
            return False, {}
        # ponytail: inspect the first datasets only; UniProt files hold ~10^5.
        for name in islice(f, 10):
            obj = f[name]
            if not isinstance(obj, h5py.Dataset) or obj.ndim not in (1, 2):
                return False, {}
            if not np.issubdtype(obj.dtype, np.number):
                return False, {}
    return True, {}


def _index_sequences(seqs):
    """Map identifiers to sequences; UniProt IDs also map by accession."""
    index = {}
    for seq in seqs:
        id_ = seq.metadata["id"]
        index[id_] = seq
        parts = id_.split("|")
        if len(parts) == 3 and parts[0] in ("sp", "tr"):
            index.setdefault(parts[1], seq)
    return index


@keyed_embed.reader(None)
def _keyed_embed_to_generator(fh, cls=None, sequences=None):
    if sequences is None:
        raise ValueError(
            "Reading keyed_embed requires `sequences`: a mapping of identifiers to "
            "sequences, or Protein objects with metadata['id']."
        )
    if not isinstance(sequences, Mapping):
        sequences = _index_sequences(sequences)

    with h5py.File(fh, "r") as f:
        for name, ds in f.items():
            id_ = ds.attrs.get("original_id", name)
            if isinstance(id_, bytes):
                id_ = id_.decode()
            try:
                seq = sequences[id_]
            except KeyError:
                raise KeyError(f"No sequence supplied for identifier {id_!r}.")
            data = ds[()]
            if cls is None:
                out = ProteinVector if data.ndim == 1 else ProteinEmbedding
            else:
                out = cls
            yield out(data, seq)
