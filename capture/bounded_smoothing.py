"""Box-constrained quadratic smoothing, using pentadiagonal active-set solves."""
import numpy as np
from scipy.linalg import solveh_banded


def bounded_smooth(q, fixed, weight):
    n = len(q)
    # H = I + weight D.T D, for D = second differences.
    diag = np.ones(n)
    off1, off2 = np.zeros(n-1), np.full(n-2, weight)
    diag[:-2] += weight
    diag[1:-1] += 4*weight
    diag[2:] += weight
    off1[:-1] -= 2*weight
    off1[1:] -= 2*weight
    band = np.zeros((3,n))
    band[0], band[1,:-1], band[2,:-2] = diag,off1,off2

    def multiply(x):
        out = diag*x
        out[:-1] += off1*x[1:]
        out[1:] += off1*x[:-1]
        out[:-2] += off2*x[2:]
        out[2:] += off2*x[:-2]
        return out

    def solve(rhs, active, values):
        a = band.copy()
        held = np.where(active,values,0.)
        b = rhs-multiply(held)
        a[0,active] = 1.
        a[1,:-1][active[:-1] | active[1:]] = 0.
        a[2,:-2][active[:-2] | active[2:]] = 0.
        b[active] = values[active]
        return solveh_banded(a,b,lower=True,check_finite=False)

    output = q.copy()
    for joint in range(q.shape[1]):
        # Minimize delta.T H delta - 2 rhs.T delta, with fixed delta=0.
        rhs = q[:,joint]-multiply(q[:,joint])
        x = solve(rhs,fixed,np.zeros(n))
        x = np.clip(x,-.4,.4)
        active = fixed | (abs(x) >= .4)
        for _ in range(10*n):
            candidate = solve(rhs,active,x)
            step = candidate-x
            free = ~active
            outside = free & (abs(candidate) > .4+1e-10)
            if outside.any():
                indices = np.flatnonzero(outside)
                ratios = (np.sign(step[indices])*.4-x[indices])/step[indices]
                k = indices[np.argmin(ratios)]
                x += max(0.,min(1.,float(ratios.min())))*step
                x[k] = np.sign(step[k])*.4
                active[k] = True
                continue
            x = candidate
            gradient = multiply(x)-rhs
            violation = np.where(active & ~fixed, gradient*np.sign(x), -np.inf)
            if violation.max() <= 1e-7:
                output[:,joint] += np.clip(x,-.4,.4)
                break
            active[np.argmax(violation)] = False
        else:
            raise ValueError('受约束平滑未达到最优条件')
    return output
