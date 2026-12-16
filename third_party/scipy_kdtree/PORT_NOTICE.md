# Native KD-tree provenance

The eight C++ source/header files are from SciPy 1.14.1, scipy/spatial/ckdtree/src.
Only build.cxx and query.cxx are compiled. SCIPY_LICENSE.txt preserves the BSD license.
The port uses std::intptr_t for the tree index type throughout the headers
and builder. Branch hints use ordinary expressions and prefetching is
disabled. Building these sources requires neither NumPy nor a Python runtime.

The wrapper builds a balanced, compact tree with a leaf size of 16 and
performs exact searches (eps = 0). At a distance tie, the order of the
returned neighbors follows the tree traversal. Floating-point roundoff
and tie ordering can vary across compilers and standard libraries.
