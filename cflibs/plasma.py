"""Física do plasma para CF-LIBS: temperatura, densidade eletrônica e composição.

Fase B do projeto. Hipóteses do CF-LIBS (Ciucci et al., 1999; Tognoni et al.,
2010): plasma em equilíbrio termodinâmico local (LTE), opticamente fino,
homogêneo e estequiométrico. A auditoria dessas hipóteses (McWhirter, SAC) é a
Fase C; :func:`criterio_mcwhirter` já está aqui por ser só uma desigualdade.

Equações
--------
Boltzmann, para uma linha k→i da espécie s (intensidade integrada I_ki):

    y = ln(I_ki · λ / (g_k A_ki)) = −E_k / (k_B T) + ln(F C_s / U_s(T))      (1)

Saha, razão entre íon e neutro do mesmo elemento:

    n_e · n_II / n_I = 2 (U_II/U_I) (2π m_e k_B T / h²)^{3/2} exp(−E_ion / k_B T)   (2)

com (2π m_e k_B T/h²)^{3/2} = 2,4147·10¹⁵ T^{3/2} cm⁻³ (T em K).

Saha-Boltzmann (Aragón & Aguilera, 2008): as linhas iônicas entram no mesmo
gráfico com E_k* = E_k + E_ion e y* = y − ln(2 (2π m_e k_B T/h²)^{3/2} / n_e).

Stark (Griem, 1974; Konjević, 1999): Δλ_S(FWHM) = 2 w (n_e / 10¹⁶ cm⁻³), com
w a meia largura de impacto eletrônico tabelada a 10¹⁶ cm⁻³.

McWhirter (1965; Cristoforetti et al., 2010): n_e ≥ 1,6·10¹² T^{1/2} (ΔE)³ cm⁻³,
T em K e ΔE em eV (maior salto de energia entre níveis adjacentes usados).

Critérios de LTE para plasma transiente e não homogêneo (Cristoforetti et
al., 2010, eqs. 9 e 11), necessários porque o McWhirter vale para plasma
estacionário e homogêneo:

    τ_rel ≈ 6,3·10⁴ / (n_e f ⟨g⟩) · ΔE (kT)^{1/2} exp(ΔE/kT)  s              (temporal)
    λ_D   ≈ 1,4·10¹² / n_e · (kT)^{3/4} (ΔE / (M f ⟨g⟩))^{1/2} exp(ΔE/2kT)  cm  (espacial)

com n_e em cm⁻³, ΔE e kT em eV, f a força de oscilador de absorção da
transição de ressonância mais lenta, ⟨g⟩ ≈ 0,2 o fator de Gaunt efetivo
(Van Regemorter, 1962) e M a massa atômica (u). O plasma precisa mudar
pouco durante τ_rel (|Δ ln T| e |Δ ln n_e| ≪ 1) e ao longo de λ_D.
Força de oscilador a partir do A_ki (Hilborn, 1982):
f_ik = 1,4992·10⁻¹⁴ λ²(nm) (g_k/g_i) A_ki.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .atomic import IONIZACAO_EV, especie_para_ion

__all__ = [
    "K_B_EV", "eV_para_K", "K_para_eV",
    "funcao_particao", "razao_saha",
    "pontos_boltzmann", "ajuste_boltzmann", "ajuste_saha_boltzmann",
    "densidade_stark", "fwhm_lorentz_de_voigt", "criterio_mcwhirter",
    "composicao_cflibs", "MASSA_ATOMICA",
    "forca_oscilador", "tempo_relaxacao", "comprimento_difusao", "criterios_lte",
    "transicao_lenta",
]

K_B_EV = 8.617333262e-5          # eV/K
SAHA_CONST = 2.4147e15           # (2π m_e k_B / h²)^{3/2} em cm⁻³ K^{-3/2}

#: Massas atômicas padrão (u), IUPAC.
MASSA_ATOMICA = {
    "H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "Na": 22.990,
    "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06, "K": 39.098,
    "Ca": 40.078, "Ti": 47.867, "Mn": 54.938, "Fe": 55.845, "Ni": 58.693,
    "Cu": 63.546, "Zn": 65.38, "Sr": 87.62, "Ba": 137.33, "Pb": 207.2,
    "Cr": 51.996, "Li": 6.94,
}


def eV_para_K(T_eV):
    """Converte temperatura de eV para K."""
    return np.asarray(T_eV, float) / K_B_EV


def K_para_eV(T_K):
    """Converte temperatura de K para eV."""
    return np.asarray(T_K, float) * K_B_EV


def funcao_particao(niveis: pd.DataFrame, T_eV: float, E_corte_eV: float | None = None) -> float:
    """U(T) = Σ g_j exp(−E_j / k_B T) sobre os níveis abaixo de ``E_corte_eV``.

    Parameters
    ----------
    niveis : pandas.DataFrame
        Colunas ``g`` e ``E_eV`` (:func:`cflibs.atomic.carregar_niveis`).
    T_eV : float
        Temperatura em eV.
    E_corte_eV : float, optional
        Truncamento (normalmente a energia de ionização menos o abaixamento
        de Debye). ``None`` usa todos os níveis.
    """
    n = niveis if E_corte_eV is None else niveis[niveis["E_eV"] < E_corte_eV]
    return float(np.sum(n["g"].to_numpy(float) * np.exp(-n["E_eV"].to_numpy(float) / T_eV)))


def razao_saha(T_eV: float, ne_cm3: float, U_I: float, U_II: float, E_ion_eV: float) -> float:
    """n_II / n_I pela equação de Saha (eq. 2 do módulo)."""
    T_K = float(eV_para_K(T_eV))
    return 2 * (U_II / U_I) * SAHA_CONST * T_K ** 1.5 * np.exp(-E_ion_eV / T_eV) / ne_cm3


def pontos_boltzmann(linhas: pd.DataFrame, col_intensidade: str = "Area_Lorentziana",
                     fator_lambda: bool = True) -> pd.DataFrame:
    """Coordenadas do gráfico de Boltzmann (eq. 1).

    Parameters
    ----------
    linhas : pandas.DataFrame
        Linhas casadas com o espectro: ``wavelength_nm``, ``Aki``, ``gk``,
        ``Ek_eV``, ``especie`` e a intensidade integrada em ``col_intensidade``.
    fator_lambda : bool, default True
        Usa ``I·λ`` (intensidade em energia convertida para fótons). Use
        ``False`` se a intensidade já estiver em contagem de fótons por unidade
        de energia.

    Returns
    -------
    pandas.DataFrame
        Cópia com ``x`` (= E_k, eV) e ``y``.
    """
    d = linhas[linhas[col_intensidade] > 0].copy()
    I = d[col_intensidade].to_numpy(float)
    lam = d["wavelength_nm"].to_numpy(float) if fator_lambda else 1.0
    d["x"] = d["Ek_eV"].to_numpy(float)
    d["y"] = np.log(I * lam / (d["gk"].to_numpy(float) * d["Aki"].to_numpy(float)))
    return d


@dataclass
class ResultadoBoltzmann:
    """Resultado de um ajuste de Boltzmann ou Saha-Boltzmann."""

    T_eV: float
    T_K: float
    sigma_T_eV: float
    interceptos: dict          # especie -> intercepto (ln(F C_s / U_s))
    r2: float
    pontos: pd.DataFrame

    def __repr__(self):
        return (f"ResultadoBoltzmann(T = {self.T_eV:.3f} ± {self.sigma_T_eV:.3f} eV "
                f"= {self.T_K:.0f} K, R² = {self.r2:.3f}, espécies = {list(self.interceptos)})")


def _ajuste_paralelo(pts: pd.DataFrame, pesos=None):
    """Retas paralelas por espécie (inclinação comum, um intercepto por espécie).

    Mínimos quadrados ponderados: y = m·x + Σ_s b_s·[espécie = s].
    """
    especies = list(dict.fromkeys(pts["especie"]))
    X = np.column_stack([pts["x"].to_numpy(float)] +
                        [(pts["especie"] == s).to_numpy(float) for s in especies])
    y = pts["y"].to_numpy(float)
    w = np.ones_like(y) if pesos is None else np.asarray(pesos, float)
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    res = y - X @ coef
    dof = max(1, len(y) - X.shape[1])
    s2 = float(np.sum(w * res**2) / dof)
    cov = s2 * np.linalg.pinv((X * w[:, None]).T @ X)
    ss_tot = float(np.sum(w * (y - np.average(y, weights=w)) ** 2))
    r2 = 1 - float(np.sum(w * res**2)) / ss_tot if ss_tot > 0 else np.nan
    return coef, cov, especies, r2


def ajuste_boltzmann(linhas: pd.DataFrame, col_intensidade: str = "Area_Lorentziana",
                     pesos: str | None = None, fator_lambda: bool = True) -> ResultadoBoltzmann:
    """Temperatura de excitação pelo gráfico de Boltzmann.

    Com mais de uma espécie, ajusta retas paralelas (mesma T, um intercepto
    por espécie), como no procedimento de Ciucci et al. (1999).

    Parameters
    ----------
    linhas : pandas.DataFrame
        Ver :func:`pontos_boltzmann`. Precisa de ao menos 2 linhas com E_k
        distintos por espécie.
    pesos : {None, 'intensidade'}, optional
        ``'intensidade'`` pondera cada ponto pela intensidade (linhas fortes
        têm menor incerteza relativa).

    Returns
    -------
    ResultadoBoltzmann
    """
    pts = pontos_boltzmann(linhas, col_intensidade, fator_lambda)
    if len(pts) < 2 or pts["x"].nunique() < 2:
        raise ValueError("São necessárias ao menos 2 linhas com energias superiores distintas.")
    w = pts[col_intensidade].to_numpy(float) if pesos == "intensidade" else None
    coef, cov, especies, r2 = _ajuste_paralelo(pts, w)
    m, sm = coef[0], np.sqrt(cov[0, 0])
    if m >= 0:
        raise ValueError(f"Inclinação não negativa ({m:.3g}): T indefinida. "
                         "Verifique autoabsorção, resposta espectral e o casamento das linhas.")
    T = -1 / m
    return ResultadoBoltzmann(T, float(eV_para_K(T)), sm / m**2,
                              dict(zip(especies, coef[1:])), r2, pts)


def ajuste_saha_boltzmann(linhas: pd.DataFrame, ne_cm3: float, T0_eV: float = 1.0,
                          col_intensidade: str = "Area_Lorentziana", iteracoes: int = 20,
                          tol: float = 1e-4, fator_lambda: bool = True) -> ResultadoBoltzmann:
    """Temperatura pelo gráfico de Saha-Boltzmann (linhas neutras e iônicas).

    As linhas de íons (``especie`` terminada em ``II``) são deslocadas para
    E_k + E_ion e y − ln(2·SAHA_CONST·T^{3/2}/n_e); como o deslocamento depende
    de T, o ajuste é iterado a partir de ``T0_eV`` (Aragón & Aguilera, 2008).
    Cada elemento ganha um único intercepto (o do neutro).
    """
    T = T0_eV
    for _ in range(iteracoes):
        pts = pontos_boltzmann(linhas, col_intensidade, fator_lambda)
        ion = pts["especie"].map(especie_para_ion).to_numpy()
        el = pts["especie"].str.split().str[0]
        E_ion = el.map(lambda e: IONIZACAO_EV.get(e, (np.nan,))[0]).to_numpy(float)
        desloc = np.log(2 * SAHA_CONST * float(eV_para_K(T)) ** 1.5 / ne_cm3)
        pts.loc[ion == 2, "x"] = pts.loc[ion == 2, "x"] + E_ion[ion == 2]
        pts.loc[ion == 2, "y"] = pts.loc[ion == 2, "y"] - desloc
        pts["especie"] = el + " I"
        coef, cov, especies, r2 = _ajuste_paralelo(pts)
        T_novo = -1 / coef[0]
        if abs(T_novo - T) < tol:
            T = T_novo
            break
        T = T_novo
    sm = np.sqrt(cov[0, 0])
    return ResultadoBoltzmann(T, float(eV_para_K(T)), sm / coef[0] ** 2,
                              dict(zip(especies, coef[1:])), r2, pts)


def fwhm_lorentz_de_voigt(fwhm_voigt, fwhm_gauss):
    """Parte Lorentziana de um perfil de Voigt (Olivero & Longbothum, 1977).

    Inverte FWHM_V ≈ 0,5346 L + √(0,2166 L² + G²).
    """
    V = np.asarray(fwhm_voigt, float)
    G = np.asarray(fwhm_gauss, float)
    a, b, c = 0.2858 - 0.2166, -1.0692 * V, V**2 - G**2
    return (-b - np.sqrt(b**2 - 4 * a * c)) / (2 * a)


def densidade_stark(fwhm_lorentz_nm, w_nm: float, fwhm_instrumental_nm: float = 0.0,
                    n_ref_cm3: float = 1e16):
    """Densidade eletrônica pelo alargamento Stark de uma linha não hidrogenoide.

    n_e = (Δλ_S / 2w) · n_ref, com Δλ_S = FWHM_Lorentz − FWHM_instrumental
    (aproximação de perfil instrumental Lorentziano; para instrumental
    Gaussiano use antes :func:`fwhm_lorentz_de_voigt`). A contribuição iônica
    e o alargamento por pressão/van der Waals são desprezados.

    Parameters
    ----------
    fwhm_lorentz_nm : float or array_like
        FWHM Lorentziano ajustado (``FWHM_Fit`` de ``picos.csv``).
    w_nm : float
        Parâmetro de impacto eletrônico (HWHM) a ``n_ref_cm3``, da literatura
        (ex.: Konjević et al., tabelas críticas). **Precisa vir com citação.**
    fwhm_instrumental_nm : float, default 0
        Largura instrumental medida (lâmpada ou linha fina).
    """
    ds = np.asarray(fwhm_lorentz_nm, float) - fwhm_instrumental_nm
    ne = np.where(ds > 0, ds / (2 * w_nm) * n_ref_cm3, np.nan)
    return ne if ne.ndim else float(ne)


def criterio_mcwhirter(ne_cm3: float, T_eV: float, delta_E_eV: float) -> dict:
    """Critério de McWhirter (condição necessária, não suficiente, de LTE).

    Returns
    -------
    dict
        ``ne_minimo``, ``ne`` e ``passa`` (bool).
    """
    ne_min = 1.6e12 * float(eV_para_K(T_eV)) ** 0.5 * delta_E_eV**3
    return {"ne_minimo": ne_min, "ne": ne_cm3, "passa": bool(ne_cm3 >= ne_min)}


def forca_oscilador(lambda_nm, Aki, gk, gi):
    """Força de oscilador de absorção f_ik a partir de A_ki (Hilborn, 1982).

    f_ik = 1,4992·10⁻¹⁴ λ²(nm) (g_k/g_i) A_ki, com A_ki em s⁻¹.
    """
    return 1.4992e-14 * np.asarray(lambda_nm, float) ** 2 * (np.asarray(gk, float)
                                                             / np.asarray(gi, float)) * np.asarray(Aki, float)


def tempo_relaxacao(ne_cm3, T_eV, delta_E_eV, f, gaunt: float = 0.2):
    """Tempo de relaxação ao equilíbrio (Cristoforetti et al., 2010, eq. 9), em s."""
    ne, T, dE = (np.asarray(x, float) for x in (ne_cm3, T_eV, delta_E_eV))
    return 6.3e4 / (ne * np.asarray(f, float) * gaunt) * dE * np.sqrt(T) * np.exp(dE / T)


def comprimento_difusao(ne_cm3, T_eV, delta_E_eV, f, massa_u, gaunt: float = 0.2):
    """Distância de difusão durante τ_rel (Cristoforetti et al., 2010, eq. 11), em cm."""
    ne, T, dE = (np.asarray(x, float) for x in (ne_cm3, T_eV, delta_E_eV))
    return (1.4e12 / ne * T ** 0.75 * np.sqrt(dE / (np.asarray(massa_u, float) * np.asarray(f, float) * gaunt))
            * np.exp(dE / (2 * T)))


def transicao_lenta(linhas: pd.DataFrame, niveis: pd.DataFrame | None = None) -> dict | None:
    """Transição de ressonância mais lenta de uma espécie (maior ΔE, E_i = 0).

    Cristoforetti et al. (2010) usam a transição de ressonância entre o
    fundamental e o primeiro excitado, a mais lenta para equilibrar; sem
    níveis completos, toma-se a linha ressonante (E_i ≈ 0) de maior ΔE na
    tabela, o caso mais exigente. ``g_i`` vem da coluna ``gi`` ou, na
    falta dela, do nível fundamental em ``niveis``.

    Returns
    -------
    dict or None
        ``lambda_nm``, ``delta_E_eV``, ``f`` e ``especie``; None se não há
        linha ressonante com A_ki.
    """
    if linhas.empty or "Ei_eV" not in linhas:
        return None
    r = linhas[(linhas["Ei_eV"].abs() < 1e-3) & linhas["Aki"].notna() & (linhas["Aki"] > 0)]
    if r.empty:
        return None
    r = r.loc[[r["Ek_eV"].idxmax()]].iloc[0]
    gi = r.get("gi", np.nan)
    if not np.isfinite(gi) and niveis is not None and not niveis.empty:
        gi = float(niveis.loc[niveis["E_eV"].abs().idxmin(), "g"])
    if not np.isfinite(gi):
        return None
    f = float(forca_oscilador(r["wavelength_nm"], r["Aki"], r["gk"], gi))
    return {"especie": r.get("especie", ""), "lambda_nm": float(r["wavelength_nm"]),
            "delta_E_eV": float(r["Ek_eV"]), "f": f}


def criterios_lte(ne_cm3: float, T_eV: float, delta_E_eV: float, f: float, massa_u: float,
                  escala_tempo_s: float | None = None, escala_comprimento_mm: float | None = 1.0,
                  gaunt: float = 0.2, tolerancia: float = 0.1,
                  serie_t_s=None, serie_T_eV=None, serie_ne_cm3=None) -> dict:
    """McWhirter + critérios temporal e espacial de Cristoforetti et al. (2010).

    Parameters
    ----------
    ne_cm3, T_eV : float
        Estado do plasma no atraso medido.
    delta_E_eV, f : float
        ΔE e força de oscilador da transição mais lenta
        (:func:`transicao_lenta`).
    massa_u : float
        Massa atômica (u).
    escala_tempo_s : float, optional
        Tempo característico de variação do plasma. Sem série temporal, usa-se
        o próprio atraso de aquisição como estimativa (T e n_e mudam numa
        escala da ordem do tempo decorrido desde o pulso). O critério passa
        se τ_rel / escala ≤ ``tolerancia``.
    escala_comprimento_mm : float, default 1
        Comprimento de variação de T e n_e (tamanho do plasma, ~1 mm em
        LIBS). Passa se λ_D / escala ≤ ``tolerancia``.
    serie_t_s, serie_T_eV, serie_ne_cm3 : array_like, optional
        Medidas em vários atrasos; se dadas, a variação relativa durante
        τ_rel é estimada pelas derivadas de ln T e ln n_e (diferenças finitas)
        e substitui a estimativa por ``escala_tempo_s``.
    tolerancia : float, default 0.1
        Variação relativa máxima aceita ("≪ 1").

    Returns
    -------
    dict
        ``tau_rel_s``, ``lambda_difusao_mm``, ``variacao_temporal``,
        ``razao_espacial``, ``passa_temporal``, ``passa_espacial`` (None se
        não avaliável) e o McWhirter (``ne_minimo``, ``passa_mcwhirter``).
    """
    tau = float(tempo_relaxacao(ne_cm3, T_eV, delta_E_eV, f, gaunt))
    lam_mm = float(comprimento_difusao(ne_cm3, T_eV, delta_E_eV, f, massa_u, gaunt)) * 10
    var_t = None
    if serie_t_s is not None and serie_T_eV is not None and len(serie_t_s) >= 2:
        t = np.asarray(serie_t_s, float)
        o = np.argsort(t)
        dlnT = np.gradient(np.log(np.asarray(serie_T_eV, float)[o]), t[o])
        taxa = np.abs(dlnT)
        if serie_ne_cm3 is not None:
            taxa = np.maximum(taxa, np.abs(np.gradient(np.log(np.asarray(serie_ne_cm3, float)[o]), t[o])))
        var_t = float(np.max(taxa) * tau)
    elif escala_tempo_s and escala_tempo_s > 0:
        var_t = tau / float(escala_tempo_s)
    razao = lam_mm / escala_comprimento_mm if escala_comprimento_mm else None
    mcw = criterio_mcwhirter(ne_cm3, T_eV, delta_E_eV)
    return {"tau_rel_s": tau, "lambda_difusao_mm": lam_mm, "variacao_temporal": var_t,
            "razao_espacial": razao,
            "passa_temporal": None if var_t is None else bool(var_t <= tolerancia),
            "passa_espacial": None if razao is None else bool(razao <= tolerancia),
            "ne_minimo": mcw["ne_minimo"], "passa_mcwhirter": mcw["passa"],
            "delta_E_eV": delta_E_eV, "f": f, "gaunt": gaunt, "tolerancia": tolerancia}


def composicao_cflibs(resultado: ResultadoBoltzmann, ne_cm3: float,
                      niveis: dict, corte_ionizacao: bool = True) -> pd.DataFrame:
    """Composição normalizada (CF-LIBS) a partir dos interceptos de Boltzmann.

    Para cada espécie com linhas: F·C_s = U_s(T)·exp(q_s). Se o elemento só
    tem linhas neutras (ou só iônicas), a outra fração vem da equação de
    Saha. Depois, ΣC = 1 fixa F (Ciucci et al., 1999; Tognoni et al., 2010).

    Parameters
    ----------
    resultado : ResultadoBoltzmann
        Saída de :func:`ajuste_boltzmann` (interceptos por espécie, ex.
        ``'Cu I'``, ``'Fe II'``).
    ne_cm3 : float
        Densidade eletrônica (Stark).
    niveis : dict
        ``{(elemento, ion): DataFrame de níveis}`` para I e II de cada elemento.
    corte_ionizacao : bool, default True
        Trunca U(T) na energia de ionização.

    Returns
    -------
    pandas.DataFrame
        ``Elemento``, ``C_I``, ``C_II`` (relativos), ``frac_atomica`` (at %/100)
        e ``frac_massica`` (wt %/100).
    """
    T = resultado.T_eV
    porelem: dict[str, dict] = {}
    for especie, q in resultado.interceptos.items():
        el, ion = especie.split()[0], especie_para_ion(especie)
        Eion = IONIZACAO_EV.get(el, (np.inf,))[ion - 1] if corte_ionizacao else None
        U = funcao_particao(niveis[(el, ion)], T, Eion)
        porelem.setdefault(el, {})[ion] = U * np.exp(q)
    linhas = []
    for el, c in porelem.items():
        U1 = funcao_particao(niveis[(el, 1)], T, IONIZACAO_EV[el][0] if corte_ionizacao else None)
        U2 = funcao_particao(niveis[(el, 2)], T, IONIZACAO_EV[el][1] if corte_ionizacao else None)
        r = razao_saha(T, ne_cm3, U1, U2, IONIZACAO_EV[el][0])
        cI = c.get(1, c.get(2, 0) / r if 2 in c else 0)
        cII = c.get(2, cI * r)
        linhas.append({"Elemento": el, "C_I": cI, "C_II": cII, "razao_saha": r})
    df = pd.DataFrame(linhas)
    tot = df["C_I"] + df["C_II"]
    df["frac_atomica"] = tot / tot.sum()
    massa = df["Elemento"].map(MASSA_ATOMICA).astype(float)
    df["frac_massica"] = df["frac_atomica"] * massa / (df["frac_atomica"] * massa).sum()
    return df
