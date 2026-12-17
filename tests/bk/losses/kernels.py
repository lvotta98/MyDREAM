"""Read the same generated ADAS and NIST tables as the local DREAM build."""
import re
import numpy as np
from quench import D
ATOM = D/'src/Atomics'

def arrays(path):
    out={}
    for line in path.read_text().splitlines():
        m=re.match(r'const real_t ((?:D|H|Ne)_\w+)\[\d+\] = \{(.*)\}',line)
        if m:
            out[m[1]]=np.fromstring(m[2],sep=',')
    return out

ADAS=arrays(ATOM/'adasdata.cpp')
IP=arrays(ATOM/'nistdata_ionization.cpp')
def binding(z,q):
    return IP[('Ne' if z==10 else 'H')+'_ionization_data'][q]
