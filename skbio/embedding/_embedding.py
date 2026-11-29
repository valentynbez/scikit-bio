# ----------------------------------------------------------------------------
# Copyright (c) 2013--, scikit-bio development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE.txt, distributed with this software.
# ----------------------------------------------------------------------------

import numpy as np
import pandas as pd
from scipy.linalg import svd
from scipy.spatial.distance import cdist, pdist

from skbio.sequence import Sequence
from skbio._base import SkbioObject
from skbio.stats.ordination import OrdinationResults
from skbio.stats.distance import DistanceMatrix
from skbio.io.descriptors import Read, Write


def _repr_helper(rstr, org_name, new_name, dim_name, regex_match, shape):
    rstr = rstr.replace(org_name, new_name)
    n_indent = 4  # see Sequence.__repr__
    indent = " " * n_indent
    rstr = rstr.replace(
        regex_match,
        f"{dim_name} dimension: {shape}\n{indent}has gaps",
    )
    return rstr


class Embedding(SkbioObject):
    r"""Embedding for a biological object.

    Parameters
    ----------
    embedding : array_like
        Embedding matrix where the first axis is indexed by `ids`.
    ids : array_like
        IDs of biological objects.

    """

    read = Read()
    write = Write()

    @property
    def embedding(self):
        r"""The embedding tensor."""
        return self._embedding

    @property
    def ids(self):
        r"""IDs corresponding to each row of the embedding."""
        # each embedding row corresponds to an id
        return self._ids

    def __init__(self, embedding, ids, **kwargs):
        embedding = np.asarray(embedding)
        # make sure that the embedding has the same length as the sequence
        ids_len = len(ids)
        if embedding.shape[0] != ids_len:
            raise ValueError(
                f"The embedding ({embedding.shape[0]}) must have the "
                f"same length as the ids ({ids_len})."
            )

        self._embedding = embedding
        self._ids = np.asarray(ids)

    def __str__(self):
        raise NotImplementedError("This method should be implemented by subclasses.")

    def bytes(self):
        r"""Bytes representation of string encoding."""
        seq = np.frombuffer(str(self).encode("ascii"), dtype=np.uint8)
        return seq


class SequenceEmbedding(Embedding):
    r"""Embedding for a biological sequence.

    Parameters
    ----------
    embedding : array_like
        The embedding of the sequence. Row vectors correspond to the latent character
        coordinates.
    sequence : str, Sequence, or 1D ndarray
        Characters representing the sequence itself.

    See Also
    --------
    Embedding
    skbio.sequence.Sequence

    """

    def __init__(self, embedding, sequence, **kwargs):
        if isinstance(sequence, Sequence):
            sequence = str(sequence)
        if isinstance(sequence, str):
            sequence = sequence.encode("ascii")
        seq = np.frombuffer(sequence, dtype=np.uint8)
        super(SequenceEmbedding, self).__init__(embedding, seq, **kwargs)
        # Embedding of a start (CLS) token, if a subclass clipped one off.
        self._cls = None

    def __str__(self):
        r"""String representation of the underlying sequence."""
        return str(self._ids.tobytes().decode("ascii"))

    @property
    def sequence(self):
        r"""String representation of the underlying sequence."""
        return str(self)

    def pool(self, method="mean"):
        r"""Pool the per-character embedding into a single vector.

        .. versionadded:: 0.7.5

        Parameters
        ----------
        method : {"mean", "max", "cls"}, optional
            Reduction over the characters of the sequence: the mean (default) or the
            element-wise maximum of the embedding rows, or "cls" to use the
            embedding of the start (CLS / BOS) token that the language model
            prepends to the sequence. "cls" requires that token to have been
            clipped off on construction (e.g., ``clip_head=True`` in
            :class:`ProteinEmbedding`), which keeps it aside rather than treating
            it as a character.

        Returns
        -------
        SequenceVector
            Vector of the same embedding dimension, of the matching vector type
            (e.g., :class:`ProteinVector` for a :class:`ProteinEmbedding`).

        Raises
        ------
        ValueError
            If `method` is not supported, if the embedding has no rows, or if
            `method` is "cls" and no start token was clipped off.

        Notes
        -----
        The start token is not stored by the ``embed`` file format, so "cls"
        pooling is unavailable on an embedding read from a file.

        Examples
        --------
        >>> import numpy as np
        >>> from skbio.embedding import ProteinEmbedding
        >>> emb = ProteinEmbedding(np.array([[1., 4.], [3., 2.]]), "AC")
        >>> emb.pool().vector
        array([2., 3.])
        >>> emb.pool("max").vector
        array([3., 4.])

        With a start token in the first row:

        >>> emb = ProteinEmbedding(np.array([[9., 9.], [1., 4.], [3., 2.]]), "AC",
        ...                        clip_head=True)
        >>> emb.pool("cls").vector
        array([9., 9.])

        """
        if method not in ("mean", "max", "cls"):
            raise ValueError(
                f"Unsupported pooling method {method!r}. Use 'mean', 'max' or 'cls'."
            )
        if method == "cls":
            if self._cls is None:
                raise ValueError(
                    "'cls' pooling requires the start token embedding, which is kept "
                    "only when clipped off on construction (e.g., clip_head=True)."
                )
            return self._vector_class(self._cls, self.sequence)
        if not self._embedding.shape[0]:
            raise ValueError("Cannot pool an embedding with no rows.")
        reduce = np.mean if method == "mean" else np.max
        return self._vector_class(reduce(self._embedding, axis=0), self.sequence)

    def __repr__(self):
        r"""Return a string representation of the SequenceEmbedding object.

        Returns
        -------
        str
            String representation of the SequenceEmbedding object.

        See Also
        --------
        skbio.sequence.Protein

        """
        seq = Sequence(self.sequence)
        rstr = _repr_helper(
            repr(seq),
            "Sequence",
            "SequenceEmbedding",
            "embedding",
            regex_match="length",
            shape=self.embedding.shape[1],
        )
        return rstr


class EmbeddingVector(Embedding):
    r"""Vector representation for a biological entity.

    Parameters
    ----------
    vector : 1D or 2D array_like
        The vector representation of the sequence. Typically a 1D array. Can also be a
        2D array with only one row.
    sequence : str, Sequence, or 1D ndarray
        Characters representing the sequence itself.

    See Also
    --------
    Embedding

    """

    def __init__(self, vector, obj, **kwargs):
        super(EmbeddingVector, self).__init__(vector, obj, **kwargs)

    def __str__(self):
        return self._ids[0].decode("ascii")

    @property
    def vector(self):
        r"""Vector representation for the biological entity."""
        return self._embedding.squeeze()

    @property
    def embedding(self):
        r"""The embedding tensor."""
        return self._embedding.reshape(1, -1)


class SequenceVector(EmbeddingVector):
    r"""Vector representation for a biological sequence.

    Parameters
    ----------
    vector : 1D or 2D array_like
        The vector representation of the sequence. Typically a 1D array. Can also be a
        2D array with only one row.
    sequence : str, Sequence, or 1D ndarray
        Characters representing the sequence itself.

    See Also
    --------
    EmbeddingVector
    skbio.sequence.Sequence

    """

    def __init__(self, vector, sequence, **kwargs):
        vector = np.atleast_2d(vector)
        if vector.shape[0] != 1:
            raise ValueError("Only one vector per sequence is allowed.")

        if isinstance(sequence, Sequence):
            sequence = str(sequence)
        if isinstance(sequence, str):
            sequence = sequence.encode("ascii")
        sequence = np.array([sequence], dtype="O")

        super(SequenceVector, self).__init__(vector, sequence, **kwargs)

    @property
    def sequence(self):
        r"""String representation of the underlying sequence."""
        return str(self)

    def __repr__(self):
        r"""Return a string representation of the SequenceVector object.

        Returns
        -------
        str
            A string representation of the SequenceVector object.

        See Also
        --------
        skbio.sequence.Sequence

        """
        seq = Sequence(str(self))
        rstr = _repr_helper(
            repr(seq),
            "Sequence",
            "SequenceVector",
            "vector",
            regex_match="length",
            shape=self.embedding.shape[1],
        )
        return rstr


SequenceEmbedding._vector_class = SequenceVector


def embed_vec_to_numpy(vectors, validate=True):
    r"""Convert an iterable of EmbeddingVector objects to a NumPy array.

    Parameters
    ----------
    vectors : iterable of EmbeddingVector objects
        An iterable of EmbeddingVector objects, or objects that
        subclass EmbeddingVector.
    validate : bool, optional
        If ``True``, validate that all vectors have the same length
        and are valid types.

    Returns
    -------
    ndarray of shape (n_objects, n_features)
        A NumPy array where n_features corresponds to the dimensionality of the latent
        space.

    Raises
    ------
    ValueError
        If the vectors do not have the same length.

    """
    vectors = list(vectors)
    if validate:
        subcls = [issubclass(type(ev), EmbeddingVector) for ev in vectors]
        if not all(subcls):
            raise ValueError(
                "Input iterable contains objects that "
                "do not subclass EmbeddingVector."
            )

        types = [type(ev) for ev in vectors]
        if not all(t == types[0] for t in types):
            raise ValueError("All objects must be of the same type.")

        lens = [len(ev.vector) for ev in vectors]
        if not all(ln == lens[0] for ln in lens):
            raise ValueError("All vectors must have the same length.")

    data = np.vstack([ev.vector for ev in vectors])
    return data


def embed_vec_to_distances(vectors, metric="cosine", validate=True):
    r"""Convert EmbeddingVector objects to a DistanceMatrix object.

    Parameters
    ----------
    vectors : iterable of EmbeddingVector objects
        An iterable of EmbeddingVector objects, or objects that
        subclass EmbeddingVector.
    metric : str or callable, optional
        The distance metric to use. Must be a valid metric for
        :func:`scipy.spatial.distance.pdist`. Default is "cosine", the common
        choice for language model embeddings.

        .. versionchanged:: 0.7.5
            The default changed from "euclidean" to "cosine".

    validate : bool, optional
        If ``True``, validate that all vectors have the same length
        and are valid types.

    Returns
    -------
    DistanceMatrix
        A distance matrix representing pairwise distances among objects calculated by
        the given metric.

    See Also
    --------
    skbio.stats.distance.DistanceMatrix

    """
    vectors = list(vectors)
    data = embed_vec_to_numpy(vectors, validate=validate)
    ids = [str(ev) for ev in vectors]
    return DistanceMatrix(pdist(data, metric), ids)


def embed_vec_to_ordination(vectors, validate=True, center=True):
    r"""Convert EmbeddingVector objects to an Ordination object.

    A singular value decomposition (SVD) is performed on the data. By default the
    data are column-centered first, which makes this a principal component analysis
    (PCA).

    Parameters
    ----------
    vectors : iterable of EmbeddingVector objects
        An iterable of EmbeddingVector objects, or objects that subclass
        EmbeddingVector.
    validate : bool, optional
        If ``True``, validate that all vectors have the same length and are valid
        types.
    center : bool, optional
        If ``True`` (default), subtract the mean vector before the decomposition, so
        that eigenvalues and proportions explained describe variance among objects.
        If ``False``, decompose the raw vectors; the first axis then mostly captures
        the mean vector.

        .. versionadded:: 0.7.5

    Returns
    -------
    OrdinationResults
        Ordination results with objects as samples and latent variables as features.

    Raises
    ------
    ValueError
        If the (centered) vectors are all zero, e.g., a single vector or identical
        vectors with ``center=True``.

    See Also
    --------
    skbio.stats.ordination.OrdinationResults

    """
    vectors = list(vectors)
    data = embed_vec_to_numpy(vectors, validate=validate)
    if center:
        data = data - data.mean(axis=0)
    u, s, vh = svd(data, full_matrices=False)
    eigvals = s**2
    if not eigvals.sum():
        raise ValueError(
            "Vectors have zero total variance (e.g., a single vector or identical "
            "vectors), so proportions explained are undefined."
        )
    short_name = "SVD"
    long_name = "Singular Value Decomposition"
    # note that we are moving half of the singular values
    # in the eigvals to the samples and the other half to the features
    # this is to help with the interpretation of the ordination
    # if visualizing with biplots
    ordr = OrdinationResults(
        short_method_name=short_name,
        long_method_name=long_name,
        eigvals=eigvals,
        proportion_explained=eigvals / eigvals.sum(),
        samples=pd.DataFrame(u @ np.diag(s), index=[str(ev) for ev in vectors]),
        features=pd.DataFrame(vh.T, index=range(data.shape[1])),
    )
    return ordr


def embed_vec_to_dataframe(vectors, validate=True):
    r"""Convert a list of SequenceVector objects to a pandas DataFrame.

    Parameters
    ----------
    vectors : iterable of EmbeddingVector objects
        An iterable of EmbeddingVector objects, or objects that
        subclass EmbeddingVector.
    validate : bool, optional
        If ``True``, validate that all vectors have the same length
        and are valid types.

    Returns
    -------
    pd.DataFrame
        Data frame containing the embedding vectors as rows (index) and object IDs as
        columns.

    See Also
    --------
    pd.DataFrame

    """
    vectors = list(vectors)
    data = embed_vec_to_numpy(vectors, validate=validate)
    return pd.DataFrame(data, index=[str(ev) for ev in vectors])


def embed_vec_knn(query, vectors, k=5, metric="cosine", validate=True):
    r"""Find the nearest neighbors of query vectors among reference vectors.

    .. versionadded:: 0.7.5

    Parameters
    ----------
    query : iterable of EmbeddingVector objects
        Vectors whose neighbors are searched for.
    vectors : iterable of EmbeddingVector objects
        Reference vectors to search among. They must have the same dimension as
        `query`.
    k : int, optional
        Number of neighbors per query. Capped at the number of reference vectors.
        Default is 5.
    metric : str or callable, optional
        The distance metric to use. Must be a valid metric for
        :func:`scipy.spatial.distance.cdist`. Default is "cosine".
    validate : bool, optional
        If ``True``, validate that the vectors in each of `query` and `vectors`
        have the same length and are valid types.

    Returns
    -------
    ids : ndarray of str of shape (n_queries, k)
        IDs of the neighbors of each query, nearest first.
    distances : ndarray of float of shape (n_queries, k)
        Distances from each query to its neighbors, in ascending order.

    Raises
    ------
    ValueError
        If `k` is not a positive integer.

    Notes
    -----
    The search is exhaustive: it computes all distances between queries and
    references. A query that is also among the references is its own nearest
    neighbor, at distance zero.

    Examples
    --------
    >>> import numpy as np
    >>> from skbio.embedding import ProteinVector, embed_vec_knn
    >>> refs = [ProteinVector(np.array(v), s) for v, s in
    ...         [([1., 0.], "AAA"), ([0., 1.], "CCC"), ([1., 1.], "GGG")]]
    >>> query = [ProteinVector(np.array([2., 0.1]), "MMM")]
    >>> ids, dists = embed_vec_knn(query, refs, k=2)
    >>> ids
    array([['AAA', 'GGG']], dtype='<U3')

    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("`k` must be a positive integer.")
    vectors = list(vectors)
    ref = embed_vec_to_numpy(vectors, validate=validate)
    qry = embed_vec_to_numpy(query, validate=validate)
    ids = np.array([str(ev) for ev in vectors])

    # ponytail: brute-force distance matrix of n_queries x n_refs in memory; batch
    # the queries or use a KD-tree / approximate index for very large sets.
    dist = cdist(qry, ref, metric)
    k = min(k, ref.shape[0])
    idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
    near = np.take_along_axis(dist, idx, axis=1)
    order = np.argsort(near, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, axis=1)
    return ids[idx], np.take_along_axis(near, order, axis=1)
