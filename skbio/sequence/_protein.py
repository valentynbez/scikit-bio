# ----------------------------------------------------------------------------
# Copyright (c) 2013--, scikit-bio development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE.txt, distributed with this software.
# ----------------------------------------------------------------------------

import numpy as np

from skbio.util._decorator import classproperty, overrides
from ._grammared_sequence import GrammaredSequence, _motifs as parent_motifs
from skbio.io.descriptors import Read, Write


class Protein(GrammaredSequence):
    r"""Store protein sequence data and optional associated metadata.

    Parameters
    ----------
    sequence : str, bytes-like, 1D ndarray (uint8 or '\|S1'), or Sequence
        Characters representing the protein sequence.
    metadata : dict, optional
        Arbitrary metadata which applies to the entire sequence.
    positional_metadata : pd.DataFrame consumable, optional
        Arbitrary per-character metadata. For example, quality scores of sequencing
        reads. Must be able to pass directly to the ``pd.DataFrame`` constructor.
    interval_metadata : IntervalMetadata, optional
        Arbitrary interval metadata which applies to intervals within the a sequence to
        store interval features (such as domains of the protein sequence).
    lowercase : bool or str, optional
        If True, lowercase sequence characters will be converted to uppercase to ensure
        they are valid IUPAC protein characters. If False (default), characters will not
        be converted. If a string, in addition to the uppercase conversion, a boolean
        array indicating which positions were originally lowercase will be stored in the
        positional metadata under this key.
    validate : bool, optional
        If True (default), validation will be performed to ensure that all sequence
        characters are in the IUPAC protein character set. Turning off validation
        (False) will improve performance. If invalid characters are present, however,
        there is **no guarantee that subsequent operations will retain the expected
        behavior.** Only turn off validation if you are certain that the sequence
        characters are valid. To store sequence data that is not IUPAC-compliant, use
        ``Sequence``.
    copy : bool, optional
        Control copying of sequence data. See :class:`Sequence` for details.

        .. versionadded:: 0.7.5

    See Also
    --------
    GrammaredSequence

    Notes
    -----
    According to the IUPAC notation [1]_ , a protein sequence may contain the
    following 20 canonical amino acids:

    +-----+---------+--------------+
    |Code |3-letter |Amino acid    |
    +=====+=========+==============+
    |``A``|Ala      |Alanine       |
    +-----+---------+--------------+
    |``C``|Cys      |Cysteine      |
    +-----+---------+--------------+
    |``D``|Asp      |Aspartic acid |
    +-----+---------+--------------+
    |``E``|Glu      |Glutamic acid |
    +-----+---------+--------------+
    |``F``|Phe      |Phenylalanine |
    +-----+---------+--------------+
    |``G``|Gly      |Glycine       |
    +-----+---------+--------------+
    |``H``|His      |Histidine     |
    +-----+---------+--------------+
    |``I``|Ile      |Isoleucine    |
    +-----+---------+--------------+
    |``K``|Lys      |Lysine        |
    +-----+---------+--------------+
    |``L``|Leu      |Leucine       |
    +-----+---------+--------------+
    |``M``|Met      |Methionine    |
    +-----+---------+--------------+
    |``N``|Asn      |Asparagine    |
    +-----+---------+--------------+
    |``P``|Pro      |Proline       |
    +-----+---------+--------------+
    |``Q``|Gln      |Glutamine     |
    +-----+---------+--------------+
    |``R``|Arg      |Arginine      |
    +-----+---------+--------------+
    |``S``|Ser      |Serine        |
    +-----+---------+--------------+
    |``T``|Thr      |Threonine     |
    +-----+---------+--------------+
    |``V``|Val      |Valine        |
    +-----+---------+--------------+
    |``W``|Trp      |Tryptophan    |
    +-----+---------+--------------+
    |``Y``|Tyr      |Tyrosine      |
    +-----+---------+--------------+

    And the following two non-canonical amino acids:

    +-----+---------+--------------+
    |Code |3-letter |Amino acid    |
    +=====+=========+==============+
    |``O``|Pyl      |Pyrrolysine   |
    +-----+---------+--------------+
    |``U``|Sec      |Selenocysteine|
    +-----+---------+--------------+

    The total of 22 amino acids listed above constitute the definite character set of
    the ``Protein`` sequence type.

    Additionally, the following four degenerate characters are defined, each of which
    representing two or more amino acids:

    +-----+---------+------------+
    |Code |3-letter |Amino acids |
    +=====+=========+============+
    |``B``|Asx      |D or N      |
    +-----+---------+------------+
    |``Z``|Glx      |E or Q      |
    +-----+---------+------------+
    |``J``|Xle      |I or L      |
    +-----+---------+------------+
    |``X``|Xaa      |All 22      |
    +-----+---------+------------+

    Plus one stop character: ``*`` (Ter), and two gap characters: ``-`` and ``.``.

    Characters other than the above 29 are not allowed. To include additional
    characters, you may create a custom alphabet using :class:`GrammaredSequence`.
    Directly modifying the alphabet of ``Protein`` may break functions that rely on the
    IUPAC alphabet.

    It should be noted that some functions do not support certain valid characters. For
    example, the BLOSUM and PAM substitution matrices do not contain ``J`` (Xle). In
    such circumstances, unsupported characters will be replaced with the wildchard
    character ``X`` to represent any of the definite amino acids.

    References
    ----------
    .. [1] Cornish-Bowden, A. (1985). Nomenclature for incompletely specified bases in
       nucleic acid sequences: recommendations 1984. Nucleic Acids Res, 13(9), 3021.

    Examples
    --------
    >>> from skbio import Protein
    >>> Protein('PAW')
    Protein
    --------------------------
    Stats:
        length: 3
        has gaps: False
        has degenerates: False
        has definites: True
        has stops: False
    --------------------------
    0 PAW

    Convert lowercase characters to uppercase:

    >>> Protein('paW', lowercase=True)
    Protein
    --------------------------
    Stats:
        length: 3
        has gaps: False
        has degenerates: False
        has definites: True
        has stops: False
    --------------------------
    0 PAW

    """

    __stop_codes = None

    read = Read()
    write = Write()

    @classproperty
    def _stop_codes(cls):
        if cls.__stop_codes is None:
            stops = cls.stop_chars
            cls.__stop_codes = np.asarray([ord(s) for s in stops])
        return cls.__stop_codes

    @classproperty
    @overrides(GrammaredSequence)
    def alphabet(cls):
        return super(Protein, cls).alphabet | cls.stop_chars

    @classproperty
    @overrides(GrammaredSequence)
    def definite_chars(cls):
        return set("ACDEFGHIKLMNOPQRSTUVWY")

    @classproperty
    @overrides(GrammaredSequence)
    def noncanonical_chars(cls):
        return set("OU")

    @classproperty
    @overrides(GrammaredSequence)
    def degenerate_map(cls):
        return {
            "B": set("DN"),
            "Z": set("EQ"),
            "J": set("IL"),
            "X": set("ACDEFGHIKLMNOPQRSTUVWY"),
        }

    @classproperty
    def stop_chars(cls):
        """Return characters representing translation stop codons.

        Returns
        -------
        set
            Characters representing translation stop codons.

        """
        return set("*")

    @classproperty
    @overrides(GrammaredSequence)
    def gap_chars(cls):
        return set("-.")

    @classproperty
    @overrides(GrammaredSequence)
    def default_gap_char(cls):
        return "-"

    @classproperty
    @overrides(GrammaredSequence)
    def wildcard_char(cls):
        return "X"

    @property
    def _motifs(self):
        return _motifs

    def stops(self):
        """Find positions containing stop characters in the protein sequence.

        Returns
        -------
        1D np.ndarray (bool)
            Boolean vector where ``True`` indicates a stop character is present
            at that position in the protein sequence.

        See Also
        --------
        has_stops

        Examples
        --------
        >>> from skbio import Protein
        >>> s = Protein('PAW')
        >>> s.stops()
        array([False, False, False], dtype=bool)
        >>> s = Protein('PAW*E*')
        >>> s.stops()
        array([False, False, False,  True, False,  True], dtype=bool)

        """
        return np.isin(self._bytes, self._stop_codes)

    def has_stops(self):
        """Determine if the sequence contains one or more stop characters.

        Returns
        -------
        bool
            Indicates whether there are one or more occurrences of stop
            characters in the protein sequence.

        Examples
        --------
        >>> from skbio import Protein
        >>> s = Protein('PAW')
        >>> s.has_stops()
        False
        >>> s = Protein('PAW*E*')
        >>> s.has_stops()
        True

        """
        return bool(self.stops().any())

    def scale(self, scale):
        r"""Look up a per-character scale along the sequence.

        A scale assigns one value, or a vector of values, to each character, such as
        a hydrophobicity scale or a set of physicochemical descriptors of amino
        acids. This method replaces each character of the sequence with its value(s).

        .. versionadded:: 0.7.5

        Parameters
        ----------
        scale : dict, pd.Series or pd.DataFrame
            Values by character. A dict maps characters to a number or to a vector of
            numbers (all of the same length); a Series is indexed by character; a
            DataFrame is indexed by character, with one column per value.

        Returns
        -------
        ndarray of float
            Array of shape ``(len(self),)`` for a scale of one value per character,
            or ``(len(self), n_values)`` for a scale of vectors.

        Raises
        ------
        ValueError
            If the sequence contains characters absent from `scale`, or if `scale`
            is empty, has keys that are not single characters, or has vectors of
            different lengths.

        See Also
        --------
        scale_profile

        Notes
        -----
        No scale is built in: values come from the caller, e.g., from the AAindex
        database [1]_ or from the publication that defines the scale. Characters
        such as gaps, stops and degenerates are looked up like any other, so they
        must be in `scale` if the sequence contains them.

        Values are looked up through a table indexed by character code, so the cost
        is linear in the sequence length.

        Scales are defined for amino acids, so this method is available on
        :class:`Protein` only, not on nucleotide sequences.

        References
        ----------
        .. [1] Kawashima, S., Pokarowski, P., Pokarowska, M., Kolinski, A., Katayama,
           T., & Kanehisa, M. (2008). AAindex: amino acid index database, progress
           report 2008. Nucleic Acids Research, 36, D202-D205.

        Examples
        --------
        >>> from skbio import Protein
        >>> scale = {"A": 1.8, "K": -3.9, "L": 3.8}
        >>> Protein("KALK").scale(scale)
        array([-3.9,  1.8,  3.8, -3.9])

        A scale of vectors gives one row per position:

        >>> import pandas as pd
        >>> scale = pd.DataFrame({"x": [1.0, 2.0], "y": [0.0, -1.0]}, index=["A", "K"])
        >>> Protein("KA").scale(scale)
        array([[ 2., -1.],
               [ 1.,  0.]])

        """
        if hasattr(scale, "index") and hasattr(scale, "to_numpy"):  # Series, frame
            keys = list(scale.index)
            values = scale.to_numpy(dtype=float)
        else:
            keys = list(scale)
            try:
                values = np.array([scale[k] for k in keys], dtype=float)
            except ValueError:
                raise ValueError("Vectors in `scale` must all have the same length.")
        if not keys:
            raise ValueError("`scale` is empty.")
        if not all(isinstance(k, str) and len(k) == 1 for k in keys):
            raise ValueError("Keys of `scale` must be single characters.")
        if values.ndim > 2:
            raise ValueError("Values of `scale` must be numbers or 1D vectors.")

        # ASCII code -> row of `values`; -1 marks characters absent from the scale.
        row = np.full(128, -1)
        row[[ord(k) for k in keys]] = np.arange(len(keys))
        idx = row[self._bytes]
        if (missing := idx < 0).any():
            chars = sorted(set(str(self)[i] for i in np.flatnonzero(missing)))
            raise ValueError(f"Characters {chars} are not in `scale`.")
        return values[idx]

    def scale_profile(self, scale, window=11):
        r"""Average a per-character scale over a sliding window.

        For example, a hydrophobicity profile, as used to find transmembrane
        segments [1]_ or surface regions of a protein.

        .. versionadded:: 0.7.5

        Parameters
        ----------
        scale : dict, pd.Series or pd.DataFrame
            Values by character, as in :meth:`scale`.
        window : int, optional
            Number of consecutive positions averaged. Default is 11.

        Returns
        -------
        ndarray of float
            Mean of the scale over each window, from the window starting at the first
            position to the one ending at the last: shape
            ``(len(self) - window + 1,)``, or ``(len(self) - window + 1, n_values)``
            for a scale of vectors. Empty if the sequence is shorter than `window`.

        Raises
        ------
        ValueError
            If `window` is not a positive integer.

        See Also
        --------
        scale

        Notes
        -----
        Element ``i`` of the profile is the mean of the scale over positions ``i``
        to ``i + window - 1``; to assign it to the central position of the window,
        it corresponds to position ``i + (window - 1) // 2``.

        References
        ----------
        .. [1] Kyte, J., & Doolittle, R. F. (1982). A simple method for displaying
           the hydropathic character of a protein. Journal of Molecular Biology,
           157(1), 105-132.

        Examples
        --------
        >>> from skbio import Protein
        >>> scale = {"A": 1.0, "K": -1.0}
        >>> Protein("AAKKA").scale_profile(scale, window=3)
        array([ 0.33333333, -0.33333333, -0.33333333])

        """
        if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
            raise ValueError("`window` must be a positive integer.")
        if window < 1:
            raise ValueError("`window` must be a positive integer.")
        values = self.scale(scale)
        n = max(len(self) - window + 1, 0)
        csum = np.cumsum(np.concatenate([np.zeros((1, *values.shape[1:])), values]), 0)
        return (csum[window : window + n] - csum[:n]) / window

    @overrides(GrammaredSequence)
    def _repr_stats(self):
        """Define custom statistics to display in the sequence's repr."""
        stats = super(Protein, self)._repr_stats()
        stats.append(("has stops", "%r" % self.has_stops()))
        return stats


_motifs = parent_motifs.copy()


@_motifs("N-glycosylation")
def _motif_nitro_glycosylation(sequence, min_length, ignore):
    """Identify N-glycosylation runs."""
    return sequence.find_with_regex("(N[^PX][ST][^PX])", ignore=ignore)


# Leave this at the bottom
_motifs.interpolate(Protein, "find_motifs")
