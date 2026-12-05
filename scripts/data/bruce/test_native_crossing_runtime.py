import unittest
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from native_crossing_runtime import prepare_fixed_sparse_pattern


class SparseRuntimeChecks(unittest.TestCase):
    def test_native_qp_triu_remains_available_and_zero_pattern_is_stable(self):
        native=SimpleNamespace(sparse=sparse)
        prepare_fixed_sparse_pattern(native)
        zero=native.sparse.csc_matrix(np.zeros((4,4)))
        mixed=native.sparse.csc_matrix(np.eye(4))
        self.assertEqual(zero.nnz,16);self.assertEqual(mixed.nnz,16)
        np.testing.assert_array_equal(zero.indices,mixed.indices)
        triangle=native.sparse.triu(mixed,format='csc')
        np.testing.assert_array_equal(triangle.toarray(),np.eye(4))
        self.assertTrue(native.sparse.issparse(triangle))


if __name__=='__main__':unittest.main()
