import numpy as np
from plasma import PlasmaParams,StixTensor
from cylinder_reference import solve_mode
from radial_benchmark import discrete_modes,shooting_determinant


def test_second_order_cylinder_mode_matches_independent_bessel_and_ode_references():
    omega=2*np.pi*1e7;radius=.025
    eps=StixTensor(PlasmaParams(.03,1e18,3.,1e7,6.64e-27,1,0.),omega).get_tensor()
    reference,error=solve_mode(3.5-.3j,omega,radius,eps)
    assert error < 1e-8
    assert abs(shooting_determinant(reference,omega,radius,eps)) < 1e-8
    errors={}
    for order,nr in [(1,40),(2,40),(2,80)]:
        vals=discrete_modes(nr,radius,omega,eps,order)
        k,res=min(vals,key=lambda x:abs(x[0]-reference))
        assert res<1e-7
        errors[order,nr]=abs(k-reference)/abs(reference)
    assert errors[2,40] < .025
    assert errors[2,80] < .008
    assert errors[2,80] < errors[2,40]/2.5
    assert errors[2,40] < errors[1,40]/10
