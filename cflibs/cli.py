"""Interface de linha de comando.

Exemplos
--------
::

    cflibs analisar Cobre_amostra.rar --elementos Cu --saida resultados/
    cflibs analisar Cobre_amostra.rar -e Cu Fe --simulador offline --html
    cflibs configuracoes Cobre_amostra.rar
    cflibs triagem Cobre_amostra.rar                 # testa ~20 elementos
    cflibs triagem Cobre_amostra.rar -c Cu Fe Ca Na
    cflibs interface                                 # abre a interface gráfica
    cflibs interface Cobre_amostra.rar
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def _configuracao(a):
    from .pipeline import Configuracao

    cfg = Configuracao.carregar(a.config) if a.config else Configuracao()
    for campo, valor in [("tolerancia", a.tolerancia), ("simulador", a.simulador), ("Te_eV", a.te),
                         ("meio_espectro", a.meio), ("criterio_presenca", a.criterio)]:
        if valor is not None:
            setattr(cfg, campo, valor)
    if a.sem_autocalibracao:
        cfg.autocalibrar = False
    if getattr(a, "savgol", None):
        cfg.savgol_janela, cfg.savgol_ordem = a.savgol
    if getattr(a, "sem_filtro_fwhm", False):
        cfg.filtrar_fwhm = False
    if getattr(a, "sem_fundo_linear", False):
        cfg.fundo_linear = False
    return cfg


def _imprimir_calibracao(r):
    cal = r.get("calibracao")
    if cal is None:
        return
    if cal.valida:
        print(f"Autocalibração: Δλ = {cal.a_nm:+.4f} nm em {cal.lambda_c_nm:.1f} nm, "
              f"σ_λ = {cal.sigma_nm:.4f} nm ({cal.n_linhas} linhas de {', '.join(cal.elementos_ref)}); "
              f"tolerância {r['tolerancia_usada']:.3f} nm; T = {r['Te_usada']:.3f} eV")
    else:
        print(f"Autocalibração não aplicada: {cal.observacao}")


def _cmd_analisar(a) -> int:
    from .pipeline import analisar

    cfg = _configuracao(a)
    r = analisar(a.entrada, a.elementos, saida=a.saida, cfg=cfg, banco_existente=a.banco)
    print(f"{len(r['picos'])} picos experimentais. Resultados em {a.saida}/")
    _imprimir_calibracao(r)
    print(f"Critério de presença: {cfg.criterio_presenca} (limiar {cfg.limiar_presenca}).")
    cols = ["Elemento", "presente", "confianca", "k_completo", "k_det_alias", "k_det",
            "N_casadas", "N_detectaveis"]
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
    if len(r["duvidas"]):
        print(f"{int((r['duvidas']['Decisao'] == 'pendente').sum())} pico(s) com dúvida: ver "
              "picos_duvidosos.csv ou a aba Dúvidas da interface.")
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
    tabela = None
    if a.tabela_stark:
        from .stark import carregar_tabela_stark

        tabela = carregar_tabela_stark(a.tabela_stark)
    resp = None
    if a.perfil:
        from .instrumento import PerfilInstrumento

        resp = PerfilInstrumento.carregar(a.perfil).obter_resposta()
        if resp is None:
            print("Aviso: o perfil não tem resposta espectral; áreas não corrigidas.")
    r = analisar_plasma(picos, a.elementos, ne_cm3=a.ne, stark=stark,
                        fwhm_instrumental_nm=a.fwhm_inst,
                        excluir_ressonantes=not a.incluir_ressonantes, saida=a.saida,
                        resposta=resp, tabela_stark=tabela,
                        atraso_s=a.atraso_us * 1e-6 if a.atraso_us else None,
                        escala_comprimento_mm=a.tamanho_mm)
    b = r["boltzmann"]
    print(f"T = {b.T_eV:.3f} ± {b.sigma_T_eV:.3f} eV ({b.T_K:.0f} K), R² = {b.r2:.3f}, "
          f"{int(r['linhas']['Usada_Boltzmann'].sum())} linhas")
    print(f"n_e = {r['ne_cm3']:.3g} cm⁻³; McWhirter: mínimo {r['mcwhirter']['ne_minimo']:.3g} -> "
          f"{'passa' if r['mcwhirter']['passa'] else 'NÃO passa'}")
    if not r["lte"].empty:
        print(r["lte"][["Elemento", "linha_nm", "tau_rel_s", "lambda_difusao_mm", "passa_temporal",
                        "passa_espacial"]].to_string(index=False))
    print(r["composicao"].to_string(index=False))
    return 0


def _cmd_triagem(a) -> int:
    from .pipeline import CANDIDATOS_PADRAO, triagem

    cfg = _configuracao(a)
    candidatos = a.candidatos or CANDIDATOS_PADRAO
    print(f"Testando {len(candidatos)} elementos: {' '.join(candidatos)}")
    r = triagem(a.entrada, candidatos, saida=a.saida, cfg=cfg, banco_existente=a.banco)
    if not r["resumo"].empty:
        _imprimir_calibracao(r)
        cols = ["Elemento", "presente", "confianca", "k_completo", "k_det_alias", "k_det",
                "N_casadas", "N_detectaveis", "k_int"]
        with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
            print(r["resumo"][cols].to_string(index=False))
    print(f"Presentes (critério {cfg.criterio_presenca}): {', '.join(r['presentes']) or 'nenhum'}")
    if not r["falhas"].empty:
        print(f"Não testados (sem dados de simulação): {', '.join(r['falhas']['Elemento'])}. "
              "Rode com internet uma vez para preencher o cache do NIST.")
    print(f"Resultados em {a.saida}/")
    return 0


def _cmd_interface(a) -> int:
    import subprocess

    app = Path(__file__).with_name("app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "false",
           "--browser.gatherUsageStats", "false"]
    if a.entrada:
        cmd += ["--", a.entrada]
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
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
    pa.add_argument("--config", help="configuracao.json salvo pela interface ou por uma análise")
    pa.add_argument("--tolerancia", type=float, help="tolerância da 1ª passada (padrão 0,2 nm)")
    pa.add_argument("--simulador", choices=["auto", "simlibs", "nist", "offline"])
    pa.add_argument("--te", type=float, help="Te inicial da simulação (padrão 1 eV)")
    pa.add_argument("--meio", choices=["ar", "vacuo", "misto"], help="meio do espectro (padrão ar)")
    pa.add_argument("--criterio", choices=["completo", "alias", "projeto"],
                        help="critério de presença (padrão completo)")
    pa.add_argument("--sem-autocalibracao", action="store_true")
    pa.add_argument("--savgol", type=int, nargs=2, metavar=("JANELA", "ORDEM"))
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
    pt.add_argument("--config", help="configuracao.json salvo pela interface ou por uma análise")
    pt.add_argument("--tolerancia", type=float, help="tolerância da 1ª passada (padrão 0,2 nm)")
    pt.add_argument("--simulador", choices=["auto", "simlibs", "nist", "offline"])
    pt.add_argument("--te", type=float, help="Te inicial da simulação (padrão 1 eV)")
    pt.add_argument("--meio", choices=["ar", "vacuo", "misto"], help="meio do espectro (padrão ar)")
    pt.add_argument("--criterio", choices=["completo", "alias", "projeto"],
                        help="critério de presença (padrão completo)")
    pt.add_argument("--sem-autocalibracao", action="store_true")
    pt.set_defaults(func=_cmd_triagem)

    pp = sub.add_parser("plasma", help="Fase B: Boltzmann, n_e, McWhirter e composição")
    pp.add_argument("picos", help="picos.csv gerado por 'analisar'")
    pp.add_argument("-e", "--elementos", nargs="+", required=True)
    pp.add_argument("--ne", type=float, help="densidade eletrônica conhecida (cm⁻³)")
    pp.add_argument("--stark", type=float, nargs="+", metavar="λ w",
                    help="pares λ_nm w_nm (parâmetro de impacto a 1e16 cm⁻³, com referência)")
    pp.add_argument("--tabela-stark", help="CSV de Stark preenchido (modelo em cflibs/data/stark.csv)")
    pp.add_argument("--perfil", help="perfil do aparelho (.json) com a resposta espectral")
    pp.add_argument("--atraso-us", type=float, help="atraso de aquisição (µs), critério temporal de LTE")
    pp.add_argument("--tamanho-mm", type=float, default=1.0, help="tamanho do plasma (mm), critério espacial")
    pp.add_argument("--fwhm-inst", type=float, default=0.0)
    pp.add_argument("--incluir-ressonantes", action="store_true")
    pp.add_argument("-o", "--saida", default="resultados")
    pp.set_defaults(func=_cmd_plasma)

    pi = sub.add_parser("interface", help="abre a interface gráfica no navegador")
    pi.add_argument("entrada", nargs="?", help=".rar ou pasta (opcional)")
    pi.set_defaults(func=_cmd_interface)

    pc = sub.add_parser("configuracoes", help="mostra as configurações de aquisição dos .esf")
    pc.add_argument("entrada")
    pc.set_defaults(func=_cmd_configuracoes)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
