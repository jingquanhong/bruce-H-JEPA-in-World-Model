"""Persistent, fixed-sparsity OSQP workspace; same WBC objective/constraints.

Explicit structural zeros allow state-dependent Jacobians to change sparsity.
This is an alternative numerical implementation requiring physics revalidation.
No robot/model/enable interface is present here.
"""
import numpy as np
import scipy.sparse as sp
import osqp


class ReusableWBCQP:
    def __init__(self):
        self.solver=None
        self.shape=None

    def solve(self,P,q,A,l,u):
        P=np.asarray(P);A=np.asarray(A)
        shape=(P.shape,A.shape)
        if self.shape is not None and self.shape!=shape:
            raise ValueError('WBC constraint structure changed')
        if self.solver is None:
            n=P.shape[0];m=A.shape[0]
            pr,pc=np.triu_indices(n)
            order=np.lexsort((pr,pc));self.pr,self.pc=pr[order],pc[order]
            self.ar=np.tile(np.arange(m),n);self.ac=np.repeat(np.arange(n),m)
            matrix_p=sp.csc_matrix((P[self.pr,self.pc],(self.pr,self.pc)),shape=P.shape)
            matrix_a=sp.csc_matrix((A[self.ar,self.ac],(self.ar,self.ac)),shape=A.shape)
            self.solver=osqp.OSQP()
            self.solver.setup(P=matrix_p,q=q,A=matrix_a,l=l,u=u,
                verbose=False,eps_abs=1e-5,eps_rel=1e-5,max_iter=4000,
                polishing=False,warm_starting=False,adaptive_rho_interval=50)
            self.shape=shape
        else:
            self.solver.update(Px=P[self.pr,self.pc],Ax=A[self.ar,self.ac],q=q,l=l,u=u)
        return self.solver.solve(raise_error=False)
