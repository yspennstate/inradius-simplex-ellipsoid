# The greatest inradius of a simplex in an ellipsoid

Zenodo: [doi:10.5281/zenodo.24708178](https://doi.org/10.5281/zenodo.24708178) (all versions).

Yitzchak Shmalo

Klamkin asked for the maximum inradius of an n-dimensional simplex inscribed in an ellipsoid with given semi-axes
a_1, ..., a_n, and noted that the question was open already in the plane. We show that the maximum is the reciprocal
of 1/a_1 + ... + 1/a_n and that every maximal simplex has its incentre at the centre of the ellipsoid. The bound comes
from an inequality of Euler type: if an ellipsoid lies in a simplex and the simplex lies in a ball of radius R, then
the semi-axes of the ellipsoid add up to at most R, whatever the positions of the three bodies. For a centred incentre
the result follows from a theorem of Gibson, Saldanha and Tomei, whose trace argument we adapt.

## Contents

- `main.tex`, [`main.pdf`](main.pdf): the paper. The source is self-contained (amsart, bibliography inline).
- `code/inradius_check.py`: carries out the construction of Section 4 for random semi-axes in dimensions 2 to 8,
  tests Theorem 1.2 on random configurations in dimensions 2 to 6, and maximises the inradius directly over simplices
  with vertices on five ellipsoids in dimensions 3 and 4. Needs NumPy and SciPy. Output in `code/inradius_check.out`,
  produced with `python -W ignore::RuntimeWarning code/inradius_check.py`, which hides NumPy's runtime warnings. It is
  a check and is not used in the proofs.

`SHA256SUMS` lists the digests of these files.
