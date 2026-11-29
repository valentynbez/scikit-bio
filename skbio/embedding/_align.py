# ----------------------------------------------------------------------------
# Copyright (c) 2013--, scikit-bio development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE.txt, distributed with this software.
# ----------------------------------------------------------------------------

import numpy as np
import pandas as pd

from skbio.alignment._path import PairAlignPath
from skbio.alignment._pair import _alloc_matrices, _init_matrices, _traceback_one
from skbio.alignment._cutils import _fill_matrix_linear


_COLUMNS = ["score", "length", "start1", "stop1", "start2", "stop2", "path"]


def _residue_matrix(emb):
    arr = np.asarray(getattr(emb, "embedding", emb), dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            "Embeddings must be per-residue, of shape (length, dimension), not "
            f"{arr.shape}."
        )
    return arr


def _cosine(X, Y):
    """Residue-by-residue cosine similarity."""
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    return np.ascontiguousarray(X @ Y.T)


def _enhance(S):
    """Average of the row- and column-wise z-scores (Kaminski et al., 2023)."""
    left = (S - S.mean(axis=0, keepdims=True)) / S.std(axis=0, keepdims=True)
    right = (S - S.mean(axis=1, keepdims=True)) / S.std(axis=1, keepdims=True)
    return np.ascontiguousarray((left + right) / 2, dtype=np.float32)


def _border_stops(H, cutoff, step):
    """Cells on the last column and last row of the score matrix to trace back from.

    Cells within `cutoff` of the top or left edge are skipped, as paths from them
    are too short. Of every `step` consecutive cells, the best-scoring one is kept.

    """
    m, n = H.shape[0] - 1, H.shape[1] - 1
    top = cutoff if m >= cutoff else 0
    left = cutoff if n >= cutoff else 0
    rows = np.r_[np.arange(top, m + 1), np.full(max(n - left, 0), m)]
    cols = np.r_[np.full(m + 1 - top, n), np.arange(n - 1, left - 1, -1)]
    if step > 1:
        size = rows.size - rows.size % step
        best = H[rows[:size], cols[:size]].reshape(-1, step).argmax(axis=1)
        best += np.arange(0, size, step)
        rows, cols = rows[best], cols[best]
    return zip(rows, cols)


def _trailing_mean(vals, window):
    """Mean of each value and the `window - 1` values before it.

    The first `window` positions take the mean of the first window.

    """
    if vals.size <= window:
        out = np.full(vals.size, vals.mean())
    else:
        csum = np.cumsum(np.r_[0, vals])
        out = np.empty(vals.size)
        out[:window] = csum[window] / window
        out[window:] = (csum[window + 1 :] - csum[1:-window]) / window
    return out


def _runs(mask):
    """Start and stop of each run of True values."""
    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def embed_align(
    emb1,
    emb2,
    gap_cost=0.5,
    window=15,
    min_len=25,
    threshold=0.2,
    step=2,
    enhance=False,
):
    r"""Find local alignments of two proteins from their per-residue embeddings.

    This is an implementation of the pLM-BLAST algorithm [1]_, which detects
    homology between proteins, including remote homology invisible to sequence
    similarity, by aligning the embeddings of their residues produced by a protein
    language model.

    .. versionadded:: 0.7.5

    Parameters
    ----------
    emb1, emb2 : SequenceEmbedding or array_like of shape (length, dimension)
        Per-residue embeddings of the two proteins, such as
        :class:`~skbio.embedding.ProteinEmbedding` objects. Must share the same
        dimension.
    gap_cost : float, optional
        Penalty of each gap position. Default is 0.5.
    window : int, optional
        Width of the moving average of similarities along an alignment path.
        Default is 15.
    min_len : int, optional
        Minimum number of residues of each protein in a reported alignment.
        Default is 25.
    threshold : float, optional
        Minimum moving average of similarities within a reported alignment.
        Default is 0.2.
    step : int, optional
        Trace back from the best of every `step` consecutive cells along the matrix
        border. 1 traces back from every cell. Larger values are faster but may miss
        alignments. Default is 2.
    enhance : bool, optional
        Replace similarities with the average of their row- and column-wise
        z-scores, which sharpens the signal of related regions [2]_. `threshold`
        then applies to z-scores rather than to cosine similarities. Default is
        False.

    Returns
    -------
    pd.DataFrame
        One row per alignment, by descending score, with columns:

        - ``score``: mean similarity of the aligned residue pairs.
        - ``length``: number of positions (aligned pairs and gaps).
        - ``start1``, ``stop1``, ``start2``, ``stop2``: aligned regions of proteins
          1 and 2, as 0-based, half-open residue indices.
        - ``path``: the alignment, as a :class:`~skbio.alignment.PairAlignPath`.

    Raises
    ------
    ValueError
        If an embedding is not 2D, or the embeddings differ in dimension.

    See Also
    --------
    skbio.alignment.pair_align
    skbio.embedding.ProteinEmbedding

    Notes
    -----
    The two proteins are compared by the cosine similarity of every pair of their
    residues. A Smith-Waterman score matrix is filled from these similarities with
    a linear gap penalty, using the same routines as
    :func:`~skbio.alignment.pair_align`. Rather than tracing back only from the
    best-scoring cell, an alignment path is traced back from cells along the last
    row and column of the matrix, so that every region of either protein is
    considered. Along each path, the similarities are smoothed by a moving average;
    runs whose average stays at or above `threshold`, and that cover at least
    `min_len` residues of each protein, are reported as alignments. Paths from
    neighboring cells yield copies of one alignment that share its start and differ
    in where they end; of these, the copy with the most similarity in excess of
    `threshold`, less `gap_cost` per gap, is reported. An alignment whose regions
    lie within those of a longer one is not reported either.

    The default parameters follow those of the pLM-BLAST program. Results are
    similar but not identical to those of pLM-BLAST, which differs as follows:

    - Its local score matrix takes no gap moves: the helper meant to find the best
      score above or to the left returns the minimum, which always includes the
      not-yet-filled current cell (0), so the fill reduces to the ungapped
      ``H[i, j] = max(0, H[i-1, j-1] + S[i-1, j-1])``. Gaps arise only in its
      greedy traceback. Here, the matrix is a standard Smith-Waterman matrix with
      a linear gap penalty, and the traceback follows it exactly.
    - Its moving average is reset to zero at any position of non-positive
      similarity, so one dissimilar residue, such as in a short insertion, splits
      an alignment. Here, it is not reset.
    - It scores an alignment over all path cells, gaps included. Here, only aligned
      residue pairs are scored.

    Score matrices of size ``len(emb1)`` by ``len(emb2)`` are held in memory. For
    searching a database, first select candidates by the similarity of pooled
    embeddings, using :meth:`~skbio.embedding.SequenceEmbedding.pool` and
    :func:`~skbio.embedding.embed_vec_knn`.

    References
    ----------
    .. [1] Kaminski, K., Ludwiczak, J., Pawlicki, K., Alva, V., & Dunin-Horkawicz,
       S. (2023). pLM-BLAST: distant homology detection based on direct comparison
       of sequence representations from protein language models. Bioinformatics,
       39(10), btad579. https://doi.org/10.1093/bioinformatics/btad579

    .. [2] Pantolini, L., Studer, G., Pereira, J., Durairaj, J., Tauriello, G., &
       Schwede, T. (2024). Embedding-based alignment: combining protein language
       models with dynamic programming alignment to detect structural similarities
       in the twilight-zone. Bioinformatics, 40(1), btad786.
       https://doi.org/10.1093/bioinformatics/btad786

    Examples
    --------
    Two proteins that share a region of 40 residues, at different positions:

    >>> import numpy as np
    >>> from skbio.embedding import ProteinEmbedding, embed_align
    >>> rng = np.random.default_rng(0)
    >>> shared = rng.normal(size=(40, 64))
    >>> emb1 = np.vstack([rng.normal(size=(30, 64)), shared])
    >>> emb2 = np.vstack([shared, rng.normal(size=(50, 64))])
    >>> hits = embed_align(ProteinEmbedding(emb1, "A" * 70),
    ...                    ProteinEmbedding(emb2, "A" * 90))
    >>> hits[["start1", "stop1", "start2", "stop2"]].values.tolist()
    [[30, 70, 0, 40]]
    >>> hits.iloc[0]["path"]
    <PairAlignPath, positions: 40, segments: 1, CIGAR: '40M'>

    """
    X, Y = _residue_matrix(emb1), _residue_matrix(emb2)
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            f"Embeddings differ in dimension: {X.shape[1]} and {Y.shape[1]}."
        )
    S = _cosine(X, Y)
    if enhance:
        S = _enhance(S)
    m, n = S.shape

    # Fill a local alignment matrix, with S as a position-specific scoring profile:
    # the score of residue i against residue j is S[i, target[j]] = S[i, j].
    gap = np.float32(gap_cost)
    matrices = _alloc_matrices(m, n, False, dtype=np.float32)
    _init_matrices(matrices, 0, gap, True, 2, 2)
    _fill_matrix_linear(matrices[0], S, np.arange(n, dtype=np.intp), gap, True)
    H = matrices[0]

    hits, gain = {}, {}
    for i, j in _border_stops(H, min_len, step):
        if H[i, j] <= 0:
            continue
        path = _traceback_one(
            i, j, matrices, 0, gap, True, 2, 2, 2, 2, np.float32(1e-5)
        )
        idx = path.to_indices()
        # gaps take the cell the path passes through, i.e., the last residue before
        cells = np.maximum.accumulate(idx, axis=1)
        vals = S[cells[0], cells[1]].astype(float)
        for start, stop in _runs(_trailing_mean(vals, window) >= threshold):
            # trim so that the alignment starts and ends with aligned residues
            matched = np.flatnonzero((idx[:, start:stop] >= 0).all(axis=0)) + start
            if matched.size == 0:
                continue
            seg = idx[:, matched[0] : matched[-1] + 1]
            key = (seg[0, 0], seg[1, 0], seg[0, -1], seg[1, -1])
            # both regions must span `min_len` residues, not just gaps
            if min(key[2] - key[0], key[3] - key[1]) + 1 < min_len:
                continue
            if key in hits:
                continue
            pairs = seg[:, (seg >= 0).all(axis=0)]
            sims = S[pairs[0], pairs[1]]
            gain[key] = float((sims - threshold).sum()) - gap_cost * (
                seg.shape[1] - sims.size
            )
            hits[key] = (
                float(sims.mean()),
                seg.shape[1],
                key[0],
                key[2] + 1,
                key[1],
                key[3] + 1,
                PairAlignPath.from_indices(seg),
            )

    # Paths traced back from neighboring border cells converge towards their start,
    # so copies of one alignment share their first residue pair and differ in where
    # they end. Keep one copy per start, as pLM-BLAST's result filter does. It keeps
    # the copy of highest mean similarity, which favors short cores (on ECOD30 that
    # lowered recovered structural pairs from 0.66 to 0.52); the copy kept here has
    # the most similarity in excess of `threshold`, less `gap_cost` per gap. Then
    # drop hits that lie within a longer one.
    # ponytail: O(hits^2) containment check; hits per pair are few.
    best = {}
    for key, hit in hits.items():
        start = (hit[2], hit[4])
        if start not in best or gain[key] > gain[best[start]]:
            best[start] = key
    kept = []
    for hit in sorted(
        (hits[k] for k in best.values()), key=lambda h: h[1], reverse=True
    ):
        if not any(
            k[2] <= hit[2] and hit[3] <= k[3] and k[4] <= hit[4] and hit[5] <= k[5]
            for k in kept
        ):
            kept.append(hit)
    df = pd.DataFrame(kept, columns=_COLUMNS)
    return df.sort_values("score", ascending=False, ignore_index=True)
