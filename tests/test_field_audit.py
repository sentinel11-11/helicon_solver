import numpy as np
from discretization import forward_difference
from field_audit import potential_projection


def test_gradient_projection_recovers_a_manufactured_potential_field():
    r=(np.arange(12)+.5)*.002;z=(np.arange(19)+.5)*.01
    phi=r[:,None]*np.exp(-3j*z[None,:])
    er=forward_difference(len(r),r[1]-r[0],order=2)@phi
    ez=(forward_difference(len(z),z[1]-z[0])@phi.T).T
    ep=1j*phi/r[:,None]
    report=potential_projection((er,ep,ez),r,z,1,radial_order=2)
    assert abs(report['gradient_norm_fraction']-1)<1e-10
    assert report['remainder_norm_fraction']<1e-20
    assert report['norm_partition_defect']<1e-10


def test_general_field_projection_partitions_geometric_norm_without_claiming_energy():
    r=(np.arange(10)+.5)*.002;z=(np.arange(15)+.5)*.01
    gen=np.random.default_rng(413)
    fields=tuple(gen.normal(size=(10,15))+1j*gen.normal(size=(10,15)) for _ in range(3))
    report=potential_projection(fields,r,z,1)
    assert 0<report['gradient_norm_fraction']<1
    assert 0<report['remainder_norm_fraction']<1
    assert report['relative_normal_equation_residual']<1e-10
    assert report['norm_partition_defect']<1e-10
