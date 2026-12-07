"""Equivalent currents for an ideal closed, balanced two-arm half helix."""
from __future__ import annotations

import numpy as np
from discretization import derivative_pair


def closed_half_helix(r,z,radius,width,z_start,length,current_density=1.,m=1,
                      handedness='right',end_smoothing=.006,axial_order=1,
                      axial_direction=1):
    """Odd-m Fourier current with two opposite arms and azimuthal end returns.

    The constant-current bulk is a half turn. Smooth end transitions represent
    finite-width end connections. Jphi=i*r/m*Dminus_z Jz is the compatible
    discretization of those returns, not a projection applied to arbitrary
    sources. Feed voltage, sheath charges and conductor impedance are omitted.
    axial_direction selects the axial current direction (+1 toward +z,
    -1 toward -z) without changing the right/left geometric handedness.
    """
    r,z=np.asarray(r,float),np.asarray(z,float)
    if int(m)!=m or m%2==0:
        raise ValueError('Closed half-helix control supports nonzero odd azimuthal modes only')
    if not 0<end_smoothing<length/2 or width<=0 or radius<=0:
        raise ValueError('Invalid closed half-helix dimensions')
    if handedness not in ('right','left'):
        raise ValueError('handedness must be right or left')
    try:
        axial_direction=float(axial_direction)
    except (TypeError,ValueError):
        raise ValueError('axial_direction must be +1 or -1')
    if axial_direction not in (-1.0,1.0):
        raise ValueError('axial_direction must be +1 or -1')
    if len(z)<3 or z_start<z[0] or z_start+length>z[-1]:
        raise ValueError('Closed half helix must lie inside the grid')
    q=(1 if handedness=='right' else -1)*np.pi/length
    rise=np.clip((z-z_start)/end_smoothing,0,1)
    fall=np.clip((z_start+length-z)/end_smoothing,0,1)
    axial=(rise*rise*(3-2*rise))*(fall*fall*(3-2*fall))
    radial=np.exp(-.5*((r-radius)/width)**2)
    norm=np.sqrt(1+(r*q)**2)
    jz=(current_density*axial_direction)*(radial/norm)[:,None]*axial[None,:]*np.exp(-1j*m*q*(z-z_start))[None,:]
    plus,minus=derivative_pair(len(z),z[1]-z[0],np.ones(len(z)),order=axial_order)
    derivative=(minus@jz.T).T
    jphi=1j*r[:,None]/m*derivative
    jr=np.zeros_like(jz)
    residual=(plus.T@jz.T).T-1j*m*jphi/r[:,None]
    charge_defect=float(np.linalg.norm(residual)/max(np.linalg.norm(derivative),1e-300))
    return (jr,jphi,jz),charge_defect
