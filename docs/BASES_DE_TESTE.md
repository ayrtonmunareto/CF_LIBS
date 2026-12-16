# Bases de dados LIBS com composição conhecida (gabarito para testes)

Levantamento de 13/12/2026. Todas são abertas. Para validar a identificação de
elementos, o que importa é ter, para cada amostra, **quais elementos estão
presentes e em que concentração**. A tabela abaixo está ordenada pela
utilidade para o nosso caso (espectrômetro Echelle de alta resolução, ar
ambiente, solos e metais).

| Base | Amostras e gabarito | Espectrômetro | Formato | Onde |
|---|---|---|---|---|
| **Multi-Parameter LIBS Reference Database of Geological Materials** (Dyar e Lepore, Mount Holyoke / NASA PDS) | 2951 alvos de referência; óxidos maiores (10) e até 64 elementos menores e traço por alvo, no rótulo de cada espectro. 484 pós de rocha dopados | vários; o **pLIBS Z-300** (180–961 nm, ≈ 0,03 nm, ar com pulso de Ar) é o mais próximo do nosso | CSV (λ + intensidade) | [doi:10.17189/b2aj-cz96](https://doi.org/10.17189/b2aj-cz96); [guia](https://pds-geosciences.wustl.edu/speclib/urn-nasa-pds-libs_reference_database/document/user_guide.pdf) |
| **Benchmark classification dataset for LIBS** (Képeš et al., *Sci. Data* 7, 53, 2020) | 138 amostras de solo (46 pós certificados misturados, 50 % gesso); composição elementar estimada com incerteza em `support_tables.xlsx` | Echelle Catalina EMU-65, R = 6000 | HDF5 (`train.h5`, `test.h5`) | [artigo](https://www.nature.com/articles/s41597-020-0396-8); figshare [10.6084/m9.figshare.c.4768790](https://doi.org/10.6084/m9.figshare.c.4768790) |
| **SuperLIBS 10K, Terra e vácuo** (Lepore, Dyar, Ytsma, 2023) | alvos de composição conhecida (mesma coleção de Mount Holyoke) | SuperLIBS, UV/VIS/VNIR | 7 CSV, 2,6 GB | [Zenodo 10287455](https://zenodo.org/records/10287455) |
| **Regolith simulant dataset** (Buday et al., Brno, 2025) | 17 simulantes lunares, 200 espectros cada; composição por XRF em `XRFAnalysis.xlsx` | não informado na página | TXT/MAT, ~2 GB | [Zenodo 15274104](https://zenodo.org/records/15274104) |
| **Raw Repeated-Pulse LIBS Spectra of Rusted Certified Alloy Steels** (Yu Sun, 2026) | aços-liga certificados (a página não lista os CRMs nem as composições; conferir dentro do ZIP) | não informado | ZIP, 68 MB | [Zenodo 22040754](https://zenodo.org/records/22040754) |
| **LIBS spectra: Fe-Co certified sample set** | ligas Fe-Co certificadas | – | – | [figshare 21984989](https://figshare.com/articles/dataset/LIBS_spectra_Fe-Co_certified_sample_set/21984989) (não consegui abrir a página daqui; conferir) |

O que faltou (busca de 15/12/2026): não achei base aberta com **vários atrasos
(gate delays)** da mesma amostra, nem de **plantas** ou **solos tropicais** com
espectros de duplo pulso, nem com Hα medido para n_e. As bases acima mudam
energia e atmosfera, não o atraso, e usam outros espectrômetros: servem para
testar identificação e calibrar pesos, não Stark, LTE ou resposta espectral,
que dependem do nosso aparelho. Para isso, o caminho é usar os padrões certificados
do próprio laboratório (CRMs de solo e de planta da Embrapa, ligas de cobre
e latão) e montar o gabarito abaixo.

## Como montar o gabarito

Um CSV por campanha, uma linha por (amostra, elemento):

```
amostra,elemento,concentracao_pct,presente
CuPuro,Cu,99.9,1
CuPuro,Zn,,0
SoloCRM_1,Fe,4.2,1
SoloCRM_1,Pb,0.0003,0
```

* `presente` = 1 se o certificado dá o elemento **acima do limite de
  detecção esperado** do LIBS (≈ 10–100 ppm, depende do elemento); 0 se está
  ausente ou abaixo. Se a coluna faltar, vale `concentracao_pct > limite`.
* Inclua elementos **ausentes** que o programa costuma testar (os 21 da
  triagem): sem eles não dá para medir falsos positivos.

## Como usar no programa

```python
from cflibs import validacao
from cflibs.pipeline import Configuracao, analisar

gab = validacao.ler_gabarito("gabarito.csv")
resumos = {nome: analisar(pasta, elementos, cfg=Configuracao())["resumo"]
           for nome, pasta in amostras.items()}
tab = validacao.comparar_com_gabarito(resumos, gab)
print(validacao.metricas_identificacao(tab))         # precisão, revocação, FP por amostra
print(validacao.bootstrap_metricas(tab))             # IC 95 % agrupado por amostra
modelo = validacao.calibrar_logistica(tab)           # pesos calibrados (item M6)
validacao.salvar_modelo(modelo, "modelo_logistico.json")
cfg = Configuracao(modelo_logistico=modelo)          # resumo ganha prob_logistica
```

A calibração logística precisa de casos presentes **e** ausentes, e de
várias amostras: com menos de ~20 pares, use `l2` maior (1 a 10) para não
superajustar.
