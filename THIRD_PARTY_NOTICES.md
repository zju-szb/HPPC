# Third-party notices

## SciPy spatial KD-tree

The files under [third_party/scipy_kdtree](third_party/scipy_kdtree) are adapted from the [SciPy 1.14.1 C++ KD-tree sources](https://github.com/scipy/scipy/tree/v1.14.1/scipy/spatial/ckdtree/src). The port uses standard C++ integer types and does not require the SciPy or NumPy runtime.

The [BSD 3-Clause license text](third_party/scipy_kdtree/SCIPY_LICENSE.txt) and [port notes](third_party/scipy_kdtree/PORT_NOTICE.md) accompany the sources. Include the applicable copyright notice, license conditions and disclaimer when redistributing binaries.

## Eigen

[Eigen](https://libeigen.gitlab.io/) is an external header-only dependency used for linear algebra. Obtain Eigen separately and consult the license files supplied with your installation. The reference build uses Eigen 3.4.0.
