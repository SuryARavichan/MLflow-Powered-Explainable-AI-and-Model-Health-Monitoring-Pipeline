import pandas as pd
from monitor import computer_population_stability_index, ks_test_feature_distribution
import numpy as np


def test_psi_no_change():
    a = np.random.normal(size = 1000)
    psi = computer_population_stability_index(a, a)
    assert psi < 1e-6 or abs(psi) < 1e-6

def test_ks_same():
    df1 = pd.DataFrame({"x": np.random.normal(size=200)})
    df2 = df1.copy()
    stat, p = ks_test_feature_distribution(df1, df2, "x")
    assert p > 0.01