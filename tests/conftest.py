import numpy as np
import pandas as pd
import pytest

# Linhas de Cu I usadas no espectro sintético (nm, amplitude relativa)
LINHAS = [(324.754, 1.0), (327.396, 0.5), (510.554, 0.15), (515.324, 0.3), (521.820, 0.45)]


def lorentz(x, a, c, fwhm):
    g = fwhm / 2
    return a * g**2 / ((x - c) ** 2 + g**2)


def espectro_sintetico(seed=0, ruido=20.0, fundo=500.0, amp=1e5, fwhm=0.06, passo=0.0125,
                       lmin=300.0, lmax=540.0):
    rng = np.random.default_rng(seed)
    x = np.arange(lmin, lmax, passo)
    y = fundo + 0.5 * (x - lmin)  # contínuo inclinado
    for c, a in LINHAS:
        y = y + lorentz(x, a * amp, c, fwhm)
    y = y + rng.normal(0, ruido, len(x))
    return pd.DataFrame({"Wavelength": x, "Intensidade": y})


@pytest.fixture
def sintetico():
    return espectro_sintetico()


def escrever_esf(caminho, df, delay=300000):
    cab = [
        "SPEC", "spectrometer name=ARYELLE", "exposure time=905", "Laser frequency=10",
        f"delay time={delay}", "ICCD gate width=100000", "ICCD gain=2000",
        "is ICCD=true", "date of measurement=11.12.2025", "time of measurement=15:52:27.198",
        "[end of file]", f"number of datapoints={len(df)}", "[data section]",
    ]
    dados = [f"{w};{i};{v};31" for i, (w, v) in enumerate(zip(df.Wavelength, df.Intensidade))]
    caminho.write_text("\n".join(cab + dados) + "\n", encoding="latin-1")
