# CF_LIBS

Biblioteca e pipeline em Python para espectros de **DP-LIBS** (LIBS de duplo pulso):
leitura dos arquivos `.esf` do espectrômetro ARYELLE, filtragem, detecção de picos,
identificação de elementos inspirada no **ALIAS** (Noël et al., 2025) e, nas próximas
fases, quantificação sem curva de calibração (**CF-LIBS**).

Embrapa Instrumentação, Laboratório de Óptica (São Carlos-SP).
Autor: Ayrton (ICMC/USP). Supervisão: Dr. Paulino Ribeiro Villas Boas.

## Instalação

```bash
pip install -e .            # pacote + CLI "cflibs"
pip install -e ".[sim,dev]" # + simLIBS (espectro teórico via NIST) e pytest
```

Para ler `.rar` é preciso um extrator no sistema (`unrar`, `unar` ou `bsdtar`).
No Colab: `!apt-get install unrar`.

Passo a passo para Windows, Linux e macOS: [docs/INSTALACAO.md](docs/INSTALACAO.md).

## Uso rápido

```bash
cflibs interface                                # interface gráfica (Streamlit)
cflibs configuracoes Cobre_amostra.rar          # parâmetros de aquisição dos .esf
cflibs triagem Cobre_amostra.rar                # testa ~20 elementos automaticamente
cflibs analisar Cobre_amostra.rar -e Cu --html  # pipeline completo -> resultados/
cflibs plasma resultados/picos.csv -e Cu --ne 1e17   # Fase B: T, McWhirter, composição
```

```python
from cflibs.pipeline import analisar, Configuracao
r = analisar("Cobre_amostra.rar", ["Cu"], saida="resultados", cfg=Configuracao())
r["resumo"]       # k_completo, k_det do ALIAS e do projeto, confiança
r["calibracao"]   # autocalibração da amostra (Δλ, σ_λ, resolução, T)
r["duvidas"]      # picos que pedem confirmação do operador
```

O passo a passo, etapa por etapa, está em `notebooks/exemplo_cflibs.ipynb`.

## Estrutura

| Módulo | Etapa do notebook | Saída |
|---|---|---|
| `cflibs/io.py` | leitura do `.rar`/`.esf`, médias, metadados | `medias.csv`, `configuracoes.csv` |
| `cflibs/preprocess.py` | PCHIP 5x, top-hat, wavelet sym8, Savitzky-Golay | `espectro_filtrado.csv` |
| `cflibs/peaks.py` | 2ª derivada, FWHM, filtro de largura, Lorentz | `picos.csv` |
| `cflibs/simulation.py` | simLIBS ou simulação offline por linhas | `simulado_<El>.csv`, `picos_simulados_<El>.csv` |
| `cflibs/matching.py` | correlação ±0,2 nm, atribuição um-para-um, ambiguidades (mais próximo, mais intenso ou pontuação), escala | `correlacao_picos_<El>.csv`, `ambiguos_<El>.csv` |
| `cflibs/kdet.py` | k_completo (padrão: ALIAS + autocalibração), k_det do ALIAS e do projeto | `resumo_kdet.csv` |
| `cflibs/calibracao.py` | autocalibração por amostra: Δλ(λ), σ_λ, resolução, ruído, T | `calibracao.csv` |
| `cflibs/instrumento.py` | perfil do aparelho: combina calibrações de amostras de referência e define a tolerância de casamento | `perfil_<nome>.json` |
| `cflibs/database.py` | banco cumulativo | `banco_picos_identificados.csv` |
| `cflibs/atomic.py` | (Fase B) NIST ASD com cache, vácuo-ar, ionização | cache em `~/.cache/cflibs` |
| `cflibs/plasma.py` | (Fase B) Boltzmann, Saha-Boltzmann, Stark, McWhirter, critérios de LTE de Cristoforetti (tempo de relaxação e difusão), composição | `plasma.csv`, `criterios_lte.csv`, `composicao.csv` |
| `cflibs/stark.py` | tabela de parâmetros Stark (w), Hα de Gigosos, n_e por linha | `ne_por_linha.csv` |
| `cflibs/resposta.py` | resposta espectral do espectrômetro (eficiência por λ, lâmpada calibrada) | dentro do perfil `.json` |
| `cflibs/validacao.py` | gabarito, métricas (precisão, revocação, FP por amostra), bootstrap e calibração logística | |
| `cflibs/plots.py` | gráficos Plotly do notebook | `.html` |
| `cflibs/pipeline.py`, `cflibs/cli.py` | pipeline em duas passadas, dúvidas e linha de comando | `picos_duvidosos.csv`, `configuracao.json` |
| `cflibs/app.py` | interface gráfica (Streamlit), em português ou inglês | |
| `cflibs/i18n.py` | traduções da interface, das tabelas e dos gráficos | |

`notebooks/CF-LIBS_pipeline_limpo.ipynb` é o notebook de referência (versão limpa);
`notebooks/arquivo/` guarda os notebooks antigos do Colab, como histórico.

## Testes

```bash
pytest
```

Os testes usam um espectro sintético. Se `Cobre_amostra.rar` estiver em
`/mnt/project-files/dados/` (ou em `CFLIBS_DADOS_COBRE`), também rodam com os dados reais.
Dados brutos não são versionados (o repositório é público).

## Licença

GPL-3.0-or-later. Copyright (C) 2026 Embrapa Instrumentação.
