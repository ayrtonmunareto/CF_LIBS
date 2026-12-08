"""Interface de linha de comando.

Exemplos
--------
::

    cflibs analisar Cobre_amostra.rar --elementos Cu --saida resultados/
    cflibs analisar Cobre_amostra.rar -e Cu Fe --simulador offline --html
    cflibs configuracoes Cobre_amostra.rar
    cflibs triagem Cobre_amostra.rar                 # testa ~20 elementos
    cflibs triagem Cobre_amostra.rar -c Cu Fe Ca Na
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def _cmd_analisar(a) -> int:
    from .pipeline import Configuracao, analisar

    cfg = Configuracao(tolerancia=a.tolerancia, simulador=a.simulador, Te_eV=a.te,
                       savgol_janela=a.savgol[0], savgol_ordem=a.savgol[1],
                       filtrar_fwhm=not a.sem_filtro_fwhm, fundo_linear=not a.sem_fundo_linear)
    r = analisar(a.entrada, a.elementos, saida=a.saida, cfg=cfg, banco_existente=a.banco)
    print(f"{len(r['picos'])} picos experimentais. Resultados em {a.saida}/")
    print("Critério de presença: k_det do ALIAS > 0,5 (k_det do projeto é diagnóstico).")
    cols = ["Elemento", "presente", "k_det_alias", "n_correlacionadas",
            "n_teoricas_na_janela", "k_det", "status_projeto"]
    with pd.option_context("display.width", 200):
        print(r["resumo"][cols].to_string(index=False))
    for el, d in r["por_elemento"].items():
        n_amb = d["ambiguos"]["Simulado_nm"].nunique() if not d["ambiguos"].empty else 0
        if n_amb:
            print(f"  {el}: {n_amb} linha(s) ambígua(s) resolvida(s) automaticamente; "
                  f"ver ambiguos_{el}.csv")
        sus = d["escala"]["suspeitas_autoabsorcao"]
        if sus:
            print(f"  {el}: linhas suspeitas de autoabsorção: "
                  + ", ".join(f"{w:.2f}" for w in sus) + " nm")
        if not d["conflitos"].empty:
            print(f"  {el}: {len(d['conflitos'])} conflito(s) com outros elementos no banco")
    if a.html:
        from . import plots
        out = Path(a.saida)
        plots.figura_picos(r["filtrado"], r["picos"]).write_html(out / "picos.html")
        for el, d in r["por_elemento"].items():
            plots.figura_correlacao(r["medias"], d["correlacao"], el, d["escala"]["par"]
                                    ).write_html(out / f"correlacao_{el}.html")
    return 0


def _cmd_plasma(a) -> int:
    from .pipeline import analisar_plasma

    picos = pd.read_csv(a.picos)
    stark = dict(zip(a.stark[0::2], a.stark[1::2])) if a.stark else None
    r = analisar_plasma(picos, a.elementos, ne_cm3=a.ne, stark=stark,
                        fwhm_instrumental_nm=a.fwhm_inst,
                        excluir_ressonantes=not a.incluir_ressonantes, saida=a.saida)
    b = r["boltzmann"]
    print(f"T = {b.T_eV:.3f} ± {b.sigma_T_eV:.3f} eV ({b.T_K:.0f} K), R² = {b.r2:.3f}, "
          f"{int(r['linhas']['Usada_Boltzmann'].sum())} linhas")
    print(f"n_e = {r['ne_cm3']:.3g} cm⁻³; McWhirter: mínimo {r['mcwhirter']['ne_minimo']:.3g} -> "
          f"{'passa' if r['mcwhirter']['passa'] else 'NÃO passa'}")
    print(r["composicao"].to_string(index=False))
    return 0


def _cmd_triagem(a) -> int:
    from .pipeline import CANDIDATOS_PADRAO, Configuracao, triagem

    cfg = Configuracao(tolerancia=a.tolerancia, simulador=a.simulador, Te_eV=a.te)
    candidatos = a.candidatos or CANDIDATOS_PADRAO
    print(f"Testando {len(candidatos)} elementos: {' '.join(candidatos)}")
    r = triagem(a.entrada, candidatos, saida=a.saida, cfg=cfg, banco_existente=a.banco)
    if not r["resumo"].empty:
        cols = ["Elemento", "presente", "k_det_alias", "k_rate", "k_sim", "k_shift", "N",
                "k_det", "status_projeto"]
        with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
            print(r["resumo"][cols].to_string(index=False))
    print(f"Presentes (k_det do ALIAS > 0,5): {', '.join(r['presentes']) or 'nenhum'}")
    if not r["falhas"].empty:
        print(f"Não testados (sem dados de simulação): {', '.join(r['falhas']['Elemento'])}. "
              "Rode com internet uma vez para preencher o cache do NIST.")
    print(f"Resultados em {a.saida}/")
    return 0


def _cmd_configuracoes(a) -> int:
    from .io import ler_conjunto, resumo_configuracoes

    _, cfg = ler_conjunto(a.entrada)
    print(resumo_configuracoes(cfg).to_string(index=False))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="cflibs", description="Pipeline DP-LIBS / CF-LIBS")
    sub = p.add_subparsers(dest="comando", required=True)

    pa = sub.add_parser("analisar", help="executa o pipeline completo")
    pa.add_argument("entrada", help=".rar, pasta com .esf ou arquivo .esf")
    pa.add_argument("-e", "--elementos", nargs="+", required=True)
    pa.add_argument("-o", "--saida", default="resultados")
    pa.add_argument("--banco", help="banco_picos_identificados.csv existente")
    pa.add_argument("--tolerancia", type=float, default=0.2)
    pa.add_argument("--simulador", choices=["auto", "simlibs", "nist", "offline"], default="auto")
    pa.add_argument("--te", type=float, default=1.0, help="Te da simulação (eV)")
    pa.add_argument("--savgol", type=int, nargs=2, default=[7, 4], metavar=("JANELA", "ORDEM"))
    pa.add_argument("--sem-filtro-fwhm", action="store_true")
    pa.add_argument("--sem-fundo-linear", action="store_true")
    pa.add_argument("--html", action="store_true", help="salva gráficos Plotly em HTML")
    pa.set_defaults(func=_cmd_analisar)

    pt = sub.add_parser("triagem", help="testa automaticamente vários elementos candidatos")
    pt.add_argument("entrada", help=".rar, pasta com .esf ou arquivo .esf")
    pt.add_argument("-c", "--candidatos", nargs="+",
                    help="elementos a testar (padrão: lista de solos/plantas/metais)")
    pt.add_argument("-o", "--saida", default="resultados")
    pt.add_argument("--banco", help="banco_picos_identificados.csv existente")
    pt.add_argument("--tolerancia", type=float, default=0.2)
    pt.add_argument("--simulador", choices=["auto", "simlibs", "nist", "offline"], default="auto")
    pt.add_argument("--te", type=float, default=1.0, help="Te da simulação (eV)")
    pt.set_defaults(func=_cmd_triagem)

    pp = sub.add_parser("plasma", help="Fase B: Boltzmann, n_e, McWhirter e composição")
    pp.add_argument("picos", help="picos.csv gerado por 'analisar'")
    pp.add_argument("-e", "--elementos", nargs="+", required=True)
    pp.add_argument("--ne", type=float, help="densidade eletrônica conhecida (cm⁻³)")
    pp.add_argument("--stark", type=float, nargs="+", metavar="λ w",
                    help="pares λ_nm w_nm (parâmetro de impacto a 1e16 cm⁻³, com referência)")
    pp.add_argument("--fwhm-inst", type=float, default=0.0)
    pp.add_argument("--incluir-ressonantes", action="store_true")
    pp.add_argument("-o", "--saida", default="resultados")
    pp.set_defaults(func=_cmd_plasma)

    pc = sub.add_parser("configuracoes", help="mostra as configurações de aquisição dos .esf")
    pc.add_argument("entrada")
    pc.set_defaults(func=_cmd_configuracoes)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
