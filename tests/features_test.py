import math

from embeddings_models.dataset import composition_split
from embeddings_models.features import element_indices, featurize

NACL = "SG 225 | a=5.640 | Cl 4a ; Na 4b"
CAO3TI = "SG 62 | a=5.470 b=7.650 c=5.380 | Ca 4c 0.03 0.98 ; O 4c 0.42 0.07 ; O 8d 0.30 0.05 0.70 ; Ti 4b"


def test_same_group_elements_share_group():
    assert element_indices("Na")[0] == element_indices("K")[0] == 1
    assert element_indices("Na")[1] != element_indices("K")[1]


def test_lanthanides_are_distinct():
    lanthanides = ["La", "Ce", "Pr", "Nd", "Lu"]
    assert len({element_indices(el) for el in lanthanides}) == len(lanthanides)


def test_nacl_features():
    f = featurize([NACL])
    assert f["sg"].tolist() == [225]
    assert f["group"].tolist() == [[17, 1]]
    assert f["period"].tolist() == [[3, 3]]
    assert f["letter"].tolist() == [[1, 2]]  # a, b
    assert f["multiplicity"].tolist() == [[4, 4]]
    log_a, log_b, log_c, cos_al, cos_be, cos_ga, log_vpa = f["lattice"][0]
    assert math.isclose(log_a, math.log(5.64), rel_tol=1e-6) and log_a == log_b == log_c
    assert abs(cos_al) < 1e-6 and abs(cos_ga) < 1e-6
    assert math.isclose(log_vpa, math.log(5.64**3 / 8), rel_tol=1e-5)


def test_padding_has_zero_multiplicity():
    f = featurize([NACL, CAO3TI])
    assert f["multiplicity"].shape == (2, 4)
    assert f["multiplicity"][0].tolist() == [4, 4, 0, 0]
    assert f["group"][0, 2:].tolist() == [0, 0]


def test_polymorphs_share_split():
    assert composition_split("TiO2") == composition_split("Ti2O4")
