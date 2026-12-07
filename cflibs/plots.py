"""Gráficos interativos (Plotly), os mesmos do notebook, como funções.

Cada função devolve uma ``plotly.graph_objects.Figure``; quem chama decide se
mostra (``fig.show()``), salva (``fig.write_html``) ou embute no Streamlit
(``st.plotly_chart``). ``Scattergl`` (WebGL) é usado para os ~200 mil pontos.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

__all__ = ["figura_picos", "figura_correlacao", "figura_inspecao", "figura_filtros",
           "figura_boltzmann"]

_LAYOUT = dict(template="plotly_white", hovermode="x unified",
               xaxis_title="Comprimento de onda (nm)", yaxis_title="Intensidade (u.a.)")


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
            x=candidatos["Experimental_nm"], y=candidatos["Intensidade_Exp"], mode="markers+text",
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
