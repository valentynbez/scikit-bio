# ----------------------------------------------------------------------------
# Copyright (c) 2013--, scikit-bio development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE.txt, distributed with this software.
# ----------------------------------------------------------------------------

from functools import lru_cache

import numpy as np

from skbio.sequence import GrammaredSequence, Protein, SubstitutionMatrix
from skbio.embedding._embedding import SequenceEmbedding, SequenceVector
from skbio.embedding._protein import ProteinEmbedding, ProteinVector


def _check_sequence(sequence):
    if not isinstance(sequence, GrammaredSequence):
        raise TypeError(
            "`sequence` must be a GrammaredSequence such as Protein or DNA, not "
            f"{type(sequence).__name__}. Wrap a string first, e.g., Protein('MKV')."
        )


def _codes(sequence):
    return np.frombuffer(str(sequence).encode("ascii"), dtype=np.uint8)


def _types(sequence):
    if isinstance(sequence, Protein):
        return ProteinEmbedding, ProteinVector
    return SequenceEmbedding, SequenceVector


@lru_cache(maxsize=None)
def _onehot_table(seqtype):
    """ASCII code -> row of weights over the sorted canonical characters."""
    chars = sorted(seqtype.canonical_chars)
    col = {c: i for i, c in enumerate(chars)}
    table = np.zeros((128, len(chars)))
    for c, i in col.items():
        table[ord(c), i] = 1.0
    for degen, expansions in seqtype.degenerate_map.items():
        idx = [col[c] for c in expansions if c in col]
        if idx:
            table[ord(degen), idx] = 1.0 / len(idx)
    table.flags.writeable = False
    return table


def onehot_embedding(sequence):
    r"""Embed a sequence by one-hot encoding of its characters.

    .. versionadded:: 0.7.5

    Parameters
    ----------
    sequence : GrammaredSequence
        Sequence to embed, such as a :class:`~skbio.sequence.Protein` or
        :class:`~skbio.sequence.DNA`.

    Returns
    -------
    SequenceEmbedding
        Embedding of shape ``(len(sequence), n_canonical)``, whose columns are the
        sorted canonical characters of the sequence type (e.g., the 20 amino acids
        of :class:`~skbio.sequence.Protein`). A :class:`ProteinEmbedding` for a
        protein sequence.

    See Also
    --------
    substitution_embedding
    skbio.sequence.GrammaredSequence.canonical_chars
    skbio.sequence.GrammaredSequence.degenerate_map

    Notes
    -----
    A degenerate character is spread evenly over the canonical characters it may
    represent; e.g., protein ``B`` (D or N) is 0.5 in each of the D and N columns.
    Characters that represent no canonical character, such as gaps and stops, are
    rows of zeros.

    Examples
    --------
    >>> from skbio import DNA
    >>> from skbio.embedding import onehot_embedding
    >>> onehot_embedding(DNA("ACGTR")).embedding
    array([[1. , 0. , 0. , 0. ],
           [0. , 1. , 0. , 0. ],
           [0. , 0. , 1. , 0. ],
           [0. , 0. , 0. , 1. ],
           [0.5, 0. , 0.5, 0. ]])

    """
    _check_sequence(sequence)
    emb_cls, _ = _types(sequence)
    return emb_cls(_onehot_table(type(sequence))[_codes(sequence)], str(sequence))


def substitution_embedding(sequence, matrix="BLOSUM62"):
    r"""Embed a sequence by the substitution scores of its characters.

    Each character is represented by its row of a substitution matrix, i.e., its
    scores against every character of the matrix alphabet.

    .. versionadded:: 0.7.5

    Parameters
    ----------
    sequence : GrammaredSequence
        Sequence to embed, typically a :class:`~skbio.sequence.Protein`.
    matrix : str or SubstitutionMatrix, optional
        Substitution matrix, or the name of one available through
        :meth:`SubstitutionMatrix.by_name
        <skbio.sequence.SubstitutionMatrix.by_name>`. Default is "BLOSUM62".

    Returns
    -------
    SequenceEmbedding
        Embedding of shape ``(len(sequence), len(matrix.alphabet))``, whose columns
        follow the matrix alphabet. A :class:`ProteinEmbedding` for a protein
        sequence.

    Raises
    ------
    ValueError
        If the sequence contains characters absent from the matrix alphabet.

    See Also
    --------
    onehot_embedding
    skbio.sequence.SubstitutionMatrix

    Examples
    --------
    >>> from skbio import Protein
    >>> from skbio.embedding import substitution_embedding
    >>> emb = substitution_embedding(Protein("MKV"))
    >>> emb.embedding.shape
    (3, 24)
    >>> emb.embedding[0, :4]  # M against A, R, N, D
    array([-1., -1., -2., -3.])

    """
    _check_sequence(sequence)
    if isinstance(matrix, str):
        matrix = SubstitutionMatrix.by_name(matrix)
    row = np.full(128, -1)
    for i, c in enumerate(matrix.alphabet):
        row[ord(c)] = i
    idx = row[_codes(sequence)]
    if (bad := idx < 0).any():
        missing = sorted(set(str(sequence)[i] for i in np.flatnonzero(bad)))
        raise ValueError(
            f"Characters {missing} are not in the alphabet of the substitution matrix."
        )
    emb_cls, _ = _types(sequence)
    return emb_cls(matrix.scores[idx].astype(float), str(sequence))


def kmer_vector(sequence, k=2, overlap=True, relative=True):
    r"""Embed a sequence as a vector of k-mer frequencies.

    .. versionadded:: 0.7.5

    Parameters
    ----------
    sequence : GrammaredSequence
        Sequence to embed, such as a :class:`~skbio.sequence.Protein` or
        :class:`~skbio.sequence.DNA`.
    k : int, optional
        Length of the k-mers. Default is 2.
    overlap : bool, optional
        Whether k-mers may overlap, as in :meth:`Sequence.kmer_frequencies
        <skbio.sequence.Sequence.kmer_frequencies>`. Default is True.
    relative : bool, optional
        If True (default), return frequencies that sum to one; otherwise counts.

    Returns
    -------
    SequenceVector
        Vector of length ``n_canonical ** k``, with one element per k-mer of
        canonical characters, in lexicographic order of the sorted canonical
        characters (e.g., ``AA, AC, ..., YY`` for protein 2-mers). A
        :class:`ProteinVector` for a protein sequence.

    Raises
    ------
    ValueError
        If `k` is not a positive integer.

    See Also
    --------
    skbio.sequence.Sequence.kmer_frequencies

    Notes
    -----
    Unlike :meth:`~skbio.sequence.Sequence.kmer_frequencies`, which reports only the
    k-mers present, the vector covers all possible k-mers, so that vectors of
    different sequences share one coordinate system. K-mers containing
    non-canonical characters (e.g., degenerates or gaps) are omitted. The vector
    length grows as ``n_canonical ** k``: 400 for protein 2-mers, 8000 for 3-mers.

    Examples
    --------
    >>> from skbio import DNA
    >>> from skbio.embedding import kmer_vector
    >>> kmer_vector(DNA("AACGT"), k=1).vector
    array([0.4, 0.2, 0.2, 0.2])
    >>> kmer_vector(DNA("AACGT"), k=2, relative=False).vector.reshape(4, 4)
    array([[1., 1., 0., 0.],
           [0., 0., 1., 0.],
           [0., 0., 0., 1.],
           [0., 0., 0., 0.]])

    """
    _check_sequence(sequence)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("`k` must be a positive integer.")
    seqtype = type(sequence)
    chars = sorted(seqtype.canonical_chars)
    n = len(chars)
    index = np.full(128, -1)  # index of each canonical character, -1 otherwise
    index[[ord(c) for c in chars]] = np.arange(n)
    idx = index[_codes(sequence)]

    counts = np.zeros(n**k)
    if idx.size >= k:
        windows = np.lib.stride_tricks.sliding_window_view(idx, k)
        if not overlap:
            windows = windows[::k]
        windows = windows[(windows >= 0).all(axis=1)]
        codes = windows @ (n ** np.arange(k - 1, -1, -1))
        counts += np.bincount(codes, minlength=n**k)
    if relative and (total := counts.sum()):
        counts /= total
    _, vec_cls = _types(sequence)
    return vec_cls(counts, str(sequence))


def scale_embedding(sequence, scale):
    r"""Embed a sequence by a per-character scale, such as amino acid descriptors.

    Each character is represented by its value(s) in a scale supplied by the user,
    e.g., a hydrophobicity scale or a set of amino acid descriptors (Kidera factors,
    Z-scales, VHSE scales and the like).

    .. versionadded:: 0.7.5

    Parameters
    ----------
    sequence : Protein
        Protein sequence to embed.
    scale : dict, pd.Series or pd.DataFrame
        Values by character, as in :meth:`Protein.scale
        <skbio.sequence.Protein.scale>`.

    Returns
    -------
    ProteinEmbedding
        Embedding of shape ``(len(sequence), n_values)``: one column for a scale of
        one value per character, else one per value (e.g., per DataFrame column).

    Raises
    ------
    TypeError
        If `sequence` is not a :class:`~skbio.sequence.Protein`: amino acid scales
        do not apply to nucleotide sequences.
    ValueError
        If the sequence contains characters absent from `scale`.

    See Also
    --------
    skbio.sequence.Protein.scale
    skbio.sequence.Protein.scale_profile
    substitution_embedding

    Notes
    -----
    This wraps :meth:`Protein.scale <skbio.sequence.Protein.scale>` in an
    embedding object, so that the
    embedding tools apply to it. In particular, the per-sequence descriptor that
    tools such as the R package Peptides report for a set of amino acid descriptors
    (the average of the descriptors over the residues) is ``.pool()`` of this
    embedding, and such vectors can be compared with
    :func:`embed_vec_to_distances` or :func:`embed_vec_knn`.

    No scale is built in; take values from the AAindex database or from the
    publication that defines the scale.

    Examples
    --------
    >>> import pandas as pd
    >>> from skbio import Protein
    >>> from skbio.embedding import scale_embedding
    >>> scale = pd.DataFrame({"f1": [0.5, -1.0, 2.0], "f2": [1.0, 0.0, -1.0]},
    ...                      index=["A", "K", "L"])
    >>> emb = scale_embedding(Protein("KALA"), scale)
    >>> emb.embedding
    array([[-1. ,  0. ],
           [ 0.5,  1. ],
           [ 2. , -1. ],
           [ 0.5,  1. ]])

    The average over residues is the per-sequence descriptor:

    >>> emb.pool().vector
    array([0.5 , 0.25])

    """
    if not isinstance(sequence, Protein):
        raise TypeError(
            "`sequence` must be a Protein, not "
            f"{type(sequence).__name__}: amino acid scales do not apply to other "
            "sequence types."
        )
    values = sequence.scale(scale)
    if values.ndim == 1:
        values = values[:, None]
    return ProteinEmbedding(values, str(sequence))
