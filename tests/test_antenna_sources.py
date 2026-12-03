import numpy as np
import pytest
from antenna_sources import closed_half_helix


def test_closed_loop_has_compatible_charge_conservation_and_opposite_end_returns():
    r=(np.arange(30)+.5)*.002;z=(np.arange(600)+.5)*.001
    (jr,jp,jz),defect=closed_half_helix(r,z,.04,.0007,.15,.1)
    assert defect<1e-12
    assert np.max(abs(jr))==0
    assert np.any(abs(jz)>0)
    i=np.argmin(abs(r-.04));q=np.pi/.1
    ideal_arm=r[i]*q*jz[i]
    returns=jp[i]-ideal_arm
    bottom=(z>.15)&(z<.156);top=(z>.244)&(z<.25);bulk=(z>.17)&(z<.23)
    assert np.linalg.norm(returns[bottom])>5*np.linalg.norm(returns[bulk])
    assert np.linalg.norm(returns[top])>5*np.linalg.norm(returns[bulk])


def test_half_helix_control_does_not_invent_even_mode_currents():
    with pytest.raises(ValueError,match='odd'):
        closed_half_helix(np.linspace(.001,.05,30),np.linspace(.001,.6,100),.04,.001,.15,.1,m=0)
