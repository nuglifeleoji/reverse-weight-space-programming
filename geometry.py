"""Exploratory analytic control for three hinges in 2D, independent of teacher data."""
from itertools import combinations, product
import numpy as np

def planes(x,y):
    # Three points define an affine piece. Demand independent support.
    a = np.c_[x,np.ones(len(x))]
    ids = np.array(list(combinations(range(len(x)),3)))
    ids = ids[np.abs(np.linalg.det(a[ids])) > 1e-4]
    if not len(ids):
        return []
    coef = np.linalg.solve(a[ids],y[ids,None])[...,0]
    masks = np.abs(coef@a.T-y) < 1e-5
    support = np.unique(masks[masks.sum(1)>=4],axis=0)
    found = {}
    for mask in support:
        for _ in range(2):
            p = np.linalg.lstsq(a[mask],y[mask],rcond=None)[0]
            mask = abs(a@p-y)<2e-6
            if mask.sum()<4:
                break
        if mask.sum()>=4 and np.linalg.matrix_rank(a[mask])==3:
            found[tuple(mask)] = p
    # Merge subsets of an already accepted patch.
    accepted = []
    for key in sorted(found,key=sum,reverse=True):
        if not any(all(not a or b for a,b in zip(key,other)) for other in accepted):
            accepted.append(key)
    return [found[key] for key in accepted[:7]]

def solve(x,y):
    patches = planes(x,y)
    # Adjacent pieces differ by one affine term. Enumerate differences,
    # possible active sides and output signs. Fit only the output intercept.
    diffs = np.array([a-b for a,b in combinations(patches,2)])
    if len(diffs)<3:
        return None,len(patches)
    signs = np.array(list(product([-1.,1.],repeat=3)))
    a = np.c_[x,np.ones(len(x))]
    best = np.inf
    for ids in combinations(range(len(diffs)),3):
        units = signs[:,:,None]*diffs[list(ids)]
        terms = np.maximum(0,units @ a.T)
        residual = y-signs @ terms
        offset = residual.mean(axis=-1)
        loss = np.square(residual-offset[:,:,None]).mean(axis=-1)
        if loss.min()<best:
            best = loss.min()
            i,j = np.unravel_index(loss.argmin(),loss.shape)
            chosen = np.r_[np.c_[units[i],signs[j]].ravel(),offset[i,j]]
    return chosen,len(patches)
