"""Gráficos interativos (Plotly), os mesmos do notebook, como funções.

Cada função devolve uma ``plotly.graph_objects.Figure``; quem chama decide se
mostra (``fig.show()``), salva (``fig.write_html``) ou embute no Streamlit
(``st.plotly_chart``). ``Scattergl`` (WebGL) é usado para os ~200 mil pontos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

__all__ = ["figura_picos", "figura_correlacao", "figura_inspecao", "figura_filtros",
           "figura_boltzmann", "figura_identificacao", "figura_lorentzianas", "figura_calibracao",
           "figura_resposta"]

#: Cores fixas por elemento (ciclo qualitativo).
_CORES = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b",
          "#e377c2", "#7f7f7f", "#bcbd22"]

_LAYOUT = dict(template="plotly_white", hovermode="x unified",
               xaxis_title="Comprimento de onda (nm)", yaxis_title="Intensidade (u.a.)")



def _altura(df):
    """Altura do marcador no espectro: intensidade bruta se existir.

    Com ``Configuracao.intensidade_liquida`` a coluna ``Intensidade_Exp``
    guarda a intensidade sem fundo; o marcador precisa da altura bruta
    para ficar em cima do pico desenhado.
    """
    if "Intensidade_Exp_Bruta" in df:
        return df["Intensidade_Exp_Bruta"].fillna(df["Intensidade_Exp"])
    return df["Intensidade_Exp"]

def _spikes(fig):
    fig.update_xaxes(showspikes=True, spikecolor="gray", spikethickness=1,
                     spikedash="dash", spikemode="across")
    return fig


def figura_filtros(filtrado: pd.DataFrame) -> go.Figure:
    """Espectro PCHIP original x suavizado (células de filtros do notebook)."""
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=filtrado["Wavelength"], y=filtrado["Intensidade_Original"],
                               name="Original (PCHIP)", line=dict(color="royalblue", width=1),
                               opacity=0.6))
    fig.add_trace(go.Scattergl(x=filtrado["Wavelength"], y=filtrado["Intensidade_Savgol"],
                               name="Top-hat + wavelet + SG", line=dict(color="firebrick", width=1)))
    fig.update_layout(title="Pré-processamento", **_LAYOUT)
    return _spikes(fig)


def figura_picos(filtrado: pd.DataFrame, picos: pd.DataFrame) -> go.Figure:
    """Espectro com os picos detectados e o FWHM no *hover*."""
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=filtrado["Wavelength"], y=filtrado["Intensidade_Original"],
                               name="Sinal original", line=dict(color="rgba(150,150,150,0.8)", width=1)))
    fig.add_trace(go.Scattergl(x=filtrado["Wavelength"], y=filtrado["Intensidade_Savgol"],
                               name="Sinal filtrado (guia)", line=dict(color="rgba(0,120,255,0.5)", width=1)))
    fig.add_trace(go.Scatter(
        x=picos["Wavelength"], y=picos["Intensidade"], mode="markers", name="Picos",
        marker=dict(color="red", size=8, symbol="diamond"), customdata=picos["FWHM_nm"],
        hovertemplate="<b>%{x:.3f} nm</b><br>I: %{y:.1f}<br>FWHM: %{customdata:.4f} nm<extra></extra>"))
    fig.update_layout(title="Picos detectados (segunda derivada)", **_LAYOUT)
    return _spikes(fig)


def figura_correlacao(medias: pd.DataFrame, correlacao: pd.DataFrame, elemento: str = "",
                      par_escala=None) -> go.Figure:
    """Espectro experimental com as linhas simuladas reescaladas (stem plot)."""
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=medias["Wavelength"], y=medias["Intensidade"], name="Experimental",
                               line=dict(color="rgba(80,80,80,0.6)", width=1)))
    xs, ys = [], []
    col = "Intensidade_Sim_Ajustada" if "Intensidade_Sim_Ajustada" in correlacao else "Intensidade_Sim"
    for _, r in correlacao.iterrows():
        xs += [r["Experimental_nm"], r["Experimental_nm"], None]
        ys += [0, r[col], None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"Simulado {elemento} (escalado)",
                             line=dict(color="red", width=1.5)))
    if par_escala:
        sel = correlacao[correlacao["Experimental_nm"].isin(par_escala)]
        fig.add_trace(go.Scatter(x=sel["Experimental_nm"], y=sel[col], mode="markers",
                                 name="Par de referência",
                                 marker=dict(symbol="circle-open", size=12, color="blue")))
    vmax = medias["Intensidade"].max()
    fig.update_layout(title=f"Experimental x simulado {elemento}",
                      yaxis_range=[-0.05 * vmax, 1.5 * vmax], **_LAYOUT)
    return _spikes(fig)


def figura_inspecao(medias: pd.DataFrame, candidatos: pd.DataFrame, sim_nm: float,
                    sim_int: float, janela: float = 0.5) -> go.Figure:
    """Mini-gráfico de uma linha ambígua (±0,5 nm, Dossiê §3.3).

    Mostra o espectro local, os candidatos numerados (índice usado em
    ``escolhas``) e a linha teórica tracejada no eixo secundário.
    """
    loc = medias[(medias["Wavelength"] - sim_nm).abs() <= janela]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=loc["Wavelength"], y=loc["Intensidade"], mode="lines",
                             line=dict(color="#95a5a6", width=1), name="Espectro"), secondary_y=False)
    if not candidatos.empty:
        fig.add_trace(go.Scatter(
            x=candidatos["Experimental_nm"], y=_altura(candidatos), mode="markers+text",
            marker=dict(color="#e74c3c", size=8), name="Candidatos",
            text=[f"[{i}] {v:.3f}" for i, v in enumerate(candidatos["Experimental_nm"])],
            textposition="top center"), secondary_y=False)
    fig.add_vline(x=sim_nm, line_dash="dash", line_color="#3498db",
                  annotation_text=f"Simulado: {sim_nm:.3f} nm")
    fig.update_yaxes(rangemode="tozero", secondary_y=False)
    fig.update_yaxes(showticklabels=False, range=[0, sim_int * 1.2], secondary_y=True)
    fig.update_layout(title=f"Inspeção de pico: {sim_nm:.3f} nm", width=550, height=350,
                      template="plotly_white", showlegend=False)
    return fig


def figura_boltzmann(resultado, linhas: pd.DataFrame | None = None) -> go.Figure:
    """Gráfico de Boltzmann: pontos usados, excluídos e retas ajustadas."""
    import numpy as np

    from .plasma import pontos_boltzmann

    pts = resultado.pontos
    fig = go.Figure()
    for esp, g in pts.groupby("especie"):
        fig.add_trace(go.Scatter(x=g["x"], y=g["y"], mode="markers", name=esp,
                                 text=[f"{w:.3f} nm" for w in g["wavelength_nm"]],
                                 hovertemplate="%{text}<br>E_k = %{x:.3f} eV<br>y = %{y:.3f}<extra></extra>"))
        xs = np.linspace(g["x"].min(), g["x"].max(), 2)
        fig.add_trace(go.Scatter(x=xs, y=-xs / resultado.T_eV + resultado.interceptos[esp],
                                 mode="lines", line=dict(dash="dash"), showlegend=False))
    if linhas is not None and "Usada_Boltzmann" in linhas:
        exc = linhas[~linhas["Usada_Boltzmann"] & (linhas["Area_Lorentziana"] > 0)]
        if not exc.empty:
            pe = pontos_boltzmann(exc)
            fig.add_trace(go.Scatter(x=pe["x"], y=pe["y"], mode="markers", name="Excluídas",
                                     marker=dict(symbol="x", color="gray"),
                                     text=[f"{w:.3f} nm" for w in pe["wavelength_nm"]]))
    fig.update_layout(title=f"Gráfico de Boltzmann: T = {resultado.T_eV:.3f} eV "
                            f"({resultado.T_K:.0f} K)", template="plotly_white",
                      xaxis_title="E_k (eV)", yaxis_title="ln(I·λ / g_k A_ki)")
    return fig


def figura_identificacao(medias: pd.DataFrame, resumo: pd.DataFrame, por_elemento: dict,
                         duvidas: pd.DataFrame | None = None, so_presentes: bool = True,
                         elementos: list | None = None, calibracao=None) -> go.Figure:
    """Espectro com os picos identificados por elemento (linhas do NIST/simLIBS).

    Cada elemento tem uma cor; o marcador fica sobre o pico experimental e a
    haste mostra a intensidade teórica reescalada. Picos da tabela de dúvidas
    pendentes aparecem com contorno amarelo. Com ``calibracao`` válida, o
    eixo do espectro é corrigido pelo mesmo Δλ(λ) aplicado aos picos.
    """
    fig = go.Figure()
    xw = medias["Wavelength"].to_numpy(float)
    if calibracao is not None and getattr(calibracao, "valida", False):
        xw = xw - calibracao.deslocamento(xw)
    fig.add_trace(go.Scattergl(x=xw, y=medias["Intensidade"], name="Experimental",
                               line=dict(color="rgba(80,80,80,0.55)", width=1), hoverinfo="skip"))
    if elementos is None:
        sel = resumo[resumo["presente"]] if so_presentes else resumo
        elementos = sel["Elemento"].tolist()
    for i, el in enumerate(elementos):
        if el not in por_elemento:
            continue
        c = por_elemento[el]["correlacao"]
        if c.empty:
            continue
        cor = _CORES[i % len(_CORES)]
        col = "Intensidade_Sim_Ajustada" if "Intensidade_Sim_Ajustada" in c else "Intensidade_Sim"
        xs, ys = [], []
        for _, r in c.iterrows():
            xs += [r["Simulado_nm"], r["Simulado_nm"], None]
            ys += [0, r[col], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=cor, width=1, dash="dot"),
                                 name=f"{el} teórico", legendgroup=el, hoverinfo="skip"))
        extra = c.get("Compartilhado_com", pd.Series([""] * len(c)))
        fig.add_trace(go.Scatter(
            x=c["Experimental_nm"], y=_altura(c), mode="markers", name=el, legendgroup=el,
            marker=dict(color=cor, size=9, symbol="diamond", line=dict(width=1, color="white")),
            customdata=np.column_stack([c["Simulado_nm"], c.get("Delta_nm", c["Erro_Absoluto"]), extra]),
            hovertemplate=(f"<b>{el}</b> %{{x:.3f}} nm<br>teórico %{{customdata[0]:.3f}} nm"
                           "<br>Δλ %{customdata[1]:.4f} nm<br>%{customdata[2]}<extra></extra>")))
    if duvidas is not None and not duvidas.empty:
        pend = duvidas[(duvidas["Decisao"] == "pendente") & duvidas["Experimental_nm"].notna()]
        if not pend.empty:
            fig.add_trace(go.Scatter(
                x=pend["Experimental_nm"], y=_altura(pend), mode="markers",
                name="Dúvida pendente", text=pend["Elemento"] + ": " + pend["Motivos"],
                marker=dict(size=16, symbol="circle-open", color="#f1c40f", line=dict(width=3)),
                hovertemplate="%{text}<extra></extra>"))
    vmax = medias["Intensidade"].max()
    fig.update_layout(title="Picos identificados (referência NIST)", yaxis_range=[-0.03 * vmax, 1.1 * vmax],
                      **_LAYOUT)
    return _spikes(fig)


def figura_lorentzianas(medias: pd.DataFrame, picos: pd.DataFrame, lmin: float, lmax: float
                        ) -> go.Figure:
    """Trecho do espectro com cada Lorentziana ajustada e a soma."""
    from .peaks import lorentziana

    loc = medias[(medias["Wavelength"] >= lmin) & (medias["Wavelength"] <= lmax)]
    x = np.linspace(lmin, lmax, 2000)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=loc["Wavelength"], y=loc["Intensidade"], mode="lines+markers",
                             name="Experimental", marker=dict(size=3),
                             line=dict(color="rgba(80,80,80,0.7)", width=1)))
    cx = "Centro_Fit" if "Centro_Fit" in picos else "Wavelength"
    pk = picos[(picos[cx] >= lmin - 0.5) & (picos[cx] <= lmax + 0.5)]
    soma = np.zeros_like(x)
    for _, r in pk.iterrows():
        if not np.isfinite(r.get("FWHM_Fit", np.nan)) or r.get("FWHM_Fit", 0) <= 0:
            continue
        y = lorentziana(x, r["Intensidade_Fit"], r[cx], r["FWHM_Fit"] / 2)
        soma += y
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(width=1, dash="dash"),
                                 name=f"{r[cx]:.3f} nm", showlegend=False,
                                 hovertemplate=(f"centro {r[cx]:.4f} nm<br>FWHM {r['FWHM_Fit']:.4f} nm"
                                                f"<br>área {r.get('Area_Lorentziana', np.nan):.1f}"
                                                "<extra></extra>")))
    fig.add_trace(go.Scatter(x=x, y=soma, mode="lines", name="Soma das Lorentzianas",
                             line=dict(color="firebrick", width=2)))
    fig.update_layout(title=f"Ajuste Lorentziano {lmin:.2f}–{lmax:.2f} nm", **_LAYOUT)
    return fig


def figura_calibracao(cal) -> go.Figure:
    """Deslocamento λ_exp − λ_ref das linhas de referência e o ajuste Δλ(λ)."""
    fig = go.Figure()
    p = cal.pontos
    if p is not None and not p.empty:
        for usada, nome, simb in [(True, "Usadas", "circle"), (False, "Rejeitadas (3σ)", "x")]:
            g = p[p["Usada_calibracao"] == usada]
            fig.add_trace(go.Scatter(x=g["wavelength_nm"], y=g["Delta_bruto_nm"], mode="markers",
                                     name=nome, marker=dict(symbol=simb, size=9),
                                     text=g["especie"],
                                     hovertemplate="%{text} %{x:.3f} nm<br>Δλ %{y:.4f} nm<extra></extra>"))
        xs = np.linspace(p["wavelength_nm"].min(), p["wavelength_nm"].max(), 50)
        if cal.valida:
            d = cal.deslocamento(xs)
            fig.add_trace(go.Scatter(x=xs, y=d, mode="lines", name="Ajuste Δλ(λ)",
                                     line=dict(color="firebrick")))
            fig.add_trace(go.Scatter(x=np.r_[xs, xs[::-1]], y=np.r_[d + 2 * cal.sigma_nm, (d - 2 * cal.sigma_nm)[::-1]],
                                     fill="toself", fillcolor="rgba(178,34,34,0.12)", line=dict(width=0),
                                     name="±2σ", hoverinfo="skip"))
    fig.update_layout(title="Autocalibração de comprimento de onda", template="plotly_white",
                      xaxis_title="λ de referência (nm)", yaxis_title="λ_exp − λ_ref (nm)")
    return fig


def figura_resposta(resposta) -> go.Figure:
    """Curva de eficiência relativa ε(λ) do espectrômetro."""
    fig = go.Figure(go.Scatter(x=resposta.lambda_nm, y=resposta.eficiencia, mode="lines",
                               line=dict(color="#2980b9"), name="ε(λ)"))
    fig.add_hline(y=resposta.frac_min, line_dash="dot", line_color="#e74c3c",
                  annotation_text="limite de confiança")
    fig.update_layout(title="Resposta espectral (eficiência relativa)", template="plotly_white",
                      xaxis_title="Comprimento de onda (nm)", yaxis_title="ε relativa", height=320)
    return fig
