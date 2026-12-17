"""Read BKLOSS1 shell data without using the DREAM interpolator."""
from functools import lru_cache
import numpy as np
from quench import table_path

@lru_cache(maxsize=2)
def shapes(filename='neon.dat'):
    tables={}
    with table_path(filename).open() as f:
        header,nd,nr=f.readline().split()
        assert header=='BKLOSS1'
        densities=np.fromstring(f.readline(),sep=' ')
        for _ in range(int(nr)):
            z,q,I,d,c,n=f.readline().split()
            raw=np.array([np.fromstring(f.readline(),sep=' ') for i in range(int(n))])
            fits=np.array([np.fromstring(f.readline(),sep=' ') for i in range(int(n)*int(nd))]).reshape(len(densities),int(n),4)
            tables[int(z),int(q)]=float(I),float(d),raw,fits
    return tables
