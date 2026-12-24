"""Compiled scoring for experiment 5."""
import numpy as np
from numba import njit
WARM=24
@njit(cache=True)
def exact(T,b0,e,x):                                   # bits per scored step with the whole window as history
    N,n=x.shape; D=len(b0); out=np.empty(N)
    for r in range(N):
        b=b0.copy(); s=0.
        for t in range(n):
            a=np.zeros(D)
            for i in range(D):
                for j in range(D): a[j]+=b[i]*T[x[r,t],i,j]
            c=0.
            for j in range(D): c+=a[j]*e[j]
            c=max(c,1e-300); b=a/c
            if t>=WARM: s-=np.log2(c)
        out[r]=s/(n-WARM)
    return out
@njit(cache=True)
def replay(T,b0,e,x,h):                                # chance that the last h symbols are reproduced, and the next-symbol chances after that
    N,n=x.shape; D=len(b0); keep=np.empty((N,n-WARM)); nxt=np.empty((N,n-WARM,4)); E=np.zeros((4,D))
    for k in range(4):
        for i in range(D):
            for j in range(D): E[k,i]+=T[k,i,j]*e[j]
    for r in range(N):
        for t in range(WARM,n):
            b=b0.copy(); p=1.
            for q in range(t-h,t):
                a=np.zeros(D)
                for i in range(D):
                    for j in range(D): a[j]+=b[i]*T[x[r,q],i,j]
                c=0.
                for j in range(D): c+=a[j]*e[j]
                c=max(c,1e-300); b=a/c; p*=c
            keep[r,t-WARM]=p; s=0.
            for k in range(4):
                v=0.
                for i in range(D): v+=b[i]*E[k,i]
                nxt[r,t-WARM,k]=max(v,0.); s+=nxt[r,t-WARM,k]
            nxt[r,t-WARM]/=s
    return keep,nxt
