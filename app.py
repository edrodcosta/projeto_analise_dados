"""Dashboard LusoEnergia · Projeto Final de Análise de Dados (UBI).

Lê o ficheiro tratado gerado por carregar_dados.ipynb:
    data/processed/household_power_consumption_tratado.csv
Se não o encontrar, permite carregá-lo diretamente no browser.

Execução:  streamlit run app.py
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="LusoEnergia · Consumo elétrico", page_icon="⚡", layout="wide")

NOMES_VARIAVEIS = {
    "Global_active_power": "Potência ativa (kW)",
    "Global_reactive_power": "Potência reativa (kVAr)",
    "Voltage": "Tensão (V)",
    "Global_intensity": "Intensidade (A)",
    "Sub_metering_1": "Cozinha (Wh/min)",
    "Sub_metering_2": "Lavandaria (Wh/min)",
    "Sub_metering_3": "Climatização/águas (Wh/min)",
}
ESTACAO = {12: "Inverno", 1: "Inverno", 2: "Inverno", 3: "Primavera", 4: "Primavera",
           5: "Primavera", 6: "Verão", 7: "Verão", 8: "Verão", 9: "Outono", 10: "Outono", 11: "Outono"}
# Variáveis que a Parte III selecionou em pelo menos 8 das 15 possibilidades (3 métodos × 5 folds)
VARS_PREVISAO = ["mm_3d_kwh", "lag_1d_kwh", "pot_max_t_kw", "sub3_t_kwh",
                 "sub123_ratio_t", "lag_2d_kwh", "pot_std_t_kw", "alvo_fim_semana"]
NOMES_PREVISAO = {
    "mm_3d_kwh": "Média móvel 3 dias (kWh)",
    "lag_1d_kwh": "Consumo de hoje (kWh)",
    "pot_max_t_kw": "Potência máxima de hoje (kW)",
    "sub3_t_kwh": "Climatização/águas de hoje (kWh)",
    "sub123_ratio_t": "Rácio das submedições de hoje",
    "lag_2d_kwh": "Consumo de anteontem (kWh)",
    "pot_std_t_kw": "Desvio padrão da potência de hoje (kW)",
    "alvo_fim_semana": "Amanhã é fim de semana (0/1)",
}


def pt(valor, casas=1):
    """Formata número com vírgula decimal e espaço como separador de milhares."""
    texto = f"{valor:,.{casas}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", " ")


def localizar_dados():
    """Procura o ficheiro tratado a partir da pasta atual e da pasta da aplicação."""
    aqui = Path(__file__).resolve()
    bases = [Path.cwd(), aqui.parent, *aqui.parents]
    for base in bases:
        candidato = base / "data" / "processed" / "household_power_consumption_tratado.csv"
        if candidato.exists():
            return candidato
    return None


@st.cache_data(show_spinner="A carregar dados…")
def carregar(origem):
    """origem: caminho (str) ou conteúdo do ficheiro carregado (bytes)."""
    if isinstance(origem, bytes):
        origem = io.BytesIO(origem)
    df = pd.read_csv(origem, sep=";", low_memory=False)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.set_index("Datetime").sort_index()
    df["imputado"] = df["imputado"].astype(bool)
    return df


def fatia(df, ini, fim):
    """Seleciona de ini a fim inclusive (datas, não timestamps)."""
    return df.loc[pd.Timestamp(ini): pd.Timestamp(fim) + pd.Timedelta(hours=23, minutes=59)]


# ---------------------------------------------------------------- fonte de dados
st.sidebar.title("⚡ LusoEnergia")
caminho = localizar_dados()
if caminho is not None:
    st.sidebar.success(f"Dados carregados de:\n\n`{caminho.name}`")
    df = carregar(str(caminho))
else:
    st.sidebar.warning("Ficheiro tratado não encontrado na pasta do projeto.")
    ficheiro = st.sidebar.file_uploader("Carregar household_power_consumption_tratado.csv", type="csv")
    if ficheiro is None:
        st.info("Carregue o ficheiro tratado na barra lateral para começar.")
        st.stop()
    df = carregar(ficheiro.getvalue())

dmin, dmax = df.index.min().date(), df.index.max().date()
st.sidebar.caption(f"Janela: {dmin:%d/%m/%Y} a {dmax:%d/%m/%Y}")

st.title("Consumo elétrico · painel de análise")
tab1, tab2, tab3, tab4 = st.tabs([
    "1 · Visão geral", "2 · Padrões de consumo", "3 · Previsão do dia seguinte", "4 · Monitorização"])

# ================================================================ 1 · VISÃO GERAL
with tab1:
    st.subheader("Visão geral e qualidade dos dados")
    energia_dia = df["Global_active_power"].resample("D").mean() * 24  # kWh/dia
    imp_dia = df["imputado"].resample("D").mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Consumo médio diário", f"{pt(energia_dia.mean())} kWh")
    c2.metric("Minutos em falta (imputados)", f"{pt(100 * df['imputado'].mean(), 2)} %")
    c3.metric("Dias sem leituras", int((imp_dia >= 1).sum()))
    c4.metric("Dias com alguma falha", int((imp_dia > 0).sum()))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=energia_dia.index, y=energia_dia.values, name="Consumo diário",
                             line=dict(color="#9ecae1", width=1)))
    fig.add_trace(go.Scatter(x=energia_dia.index, y=energia_dia.rolling(7, min_periods=1).mean(),
                             name="Média móvel 7 dias", line=dict(color="#1f4e79", width=2.5)))
    fig.update_layout(title="Consumo diário (kWh)", height=380, hovermode="x unified",
                      legend=dict(orientation="h", y=1.12), margin=dict(t=70))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("'Dias sem leituras' conta dias com todos os minutos em falta. Nesta janela o valor é zero, "
               "porque as falhas são curtas e estão distribuídas por 25 dias.")

# ================================================================ 2 · PADRÕES
with tab2:
    st.subheader("Sazonalidade e perfis diários")
    f1, f2, f3, f4 = st.columns([1.2, 2, 1.5, 1.5])
    granularidade = f1.radio("Granularidade", ["Horária", "Diária", "Mensal"], index=1, horizontal=True)
    regra = {"Horária": "h", "Diária": "D", "Mensal": "ME"}[granularidade]
    variavel = f2.selectbox("Variável", list(NOMES_VARIAVEIS), format_func=NOMES_VARIAVEIS.get)
    intervalo = f3.date_input("Intervalo de datas", value=(dmin, dmax), min_value=dmin, max_value=dmax,
                              key="intervalo_padroes")
    if not (isinstance(intervalo, tuple) and len(intervalo) == 2):
        st.info("Selecione a data inicial e a data final.")
        st.stop()
    ini, fim = intervalo
    sub = fatia(df, ini, fim)

    serie = sub[variavel].resample(regra).mean()
    fig = go.Figure(go.Scatter(x=serie.index, y=serie.values, mode="lines",
                               line=dict(color="#1f4e79", width=1.5), name=NOMES_VARIAVEIS[variavel]))
    fig.update_layout(title=f"{NOMES_VARIAVEIS[variavel]} · granularidade {granularidade.lower()}",
                      height=340, yaxis_title=NOMES_VARIAVEIS[variavel], margin=dict(t=60))
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    perfil = (sub.assign(tipo=np.where(sub.index.dayofweek >= 5, "Fim de semana", "Dia útil"),
                         hora=sub.index.hour)
              .groupby(["hora", "tipo"])[variavel].mean().reset_index())
    fig_p = px.line(perfil, x="hora", y=variavel, color="tipo", markers=True,
                    labels={"hora": "Hora do dia", variavel: NOMES_VARIAVEIS[variavel], "tipo": ""},
                    title="Perfil médio por hora: dia útil vs fim de semana", height=360)
    col_a.plotly_chart(fig_p, use_container_width=True)

    @st.cache_data(show_spinner="A calcular PCA dos perfis diários…")
    def pca_perfis(_df, ini_s, fim_s):
        s = _df.loc[ini_s:fim_s + " 23:59", "Global_active_power"]
        tab = pd.DataFrame({"kw": s.values, "dia": s.index.normalize(), "hora": s.index.hour})
        mat = tab.pivot_table(index="dia", columns="hora", values="kw", aggfunc="mean").dropna()
        if len(mat) < 5:
            return None, None
        pca = PCA(n_components=2, random_state=42)
        z = pca.fit_transform(StandardScaler().fit_transform(mat))
        resultado = pd.DataFrame({
            "PC1": z[:, 0], "PC2": z[:, 1],
            "Data": mat.index.strftime("%d/%m/%Y"),
            "Estação": [ESTACAO[d.month] for d in mat.index],
            "Tipo de dia": np.where(mat.index.dayofweek >= 5, "Fim de semana", "Dia útil"),
        })
        return resultado, pca.explained_variance_ratio_ * 100

    pca_df, var_exp = pca_perfis(df, str(ini), str(fim))
    if pca_df is None:
        col_b.info("Intervalo com poucos dias completos para o PCA.")
    else:
        cor = col_b.radio("Colorir por", ["Estação", "Tipo de dia"], horizontal=True, key="cor_pca")
        fig_pca = px.scatter(pca_df, x="PC1", y="PC2", color=cor, hover_data=["Data", "Estação", "Tipo de dia"],
                             title="Projeção PCA dos perfis diários (uma bola = um dia)", height=330,
                             labels={"PC1": f"PC1 ({pt(var_exp[0])}% var.)",
                                     "PC2": f"PC2 ({pt(var_exp[1])}% var.)"})
        fig_pca.update_traces(marker=dict(size=7, opacity=0.8))
        col_b.plotly_chart(fig_pca, use_container_width=True)
    st.caption("Em PC1, valores altos correspondem a dias de consumo elevado ao longo do dia. "
               "Em PC2, valores altos indicam consumo noturno relativamente maior. "
               "O t-SNE não está incluído: as distâncias não são comparáveis entre execuções.")

# ================================================================ 3 · PREVISÃO
@st.cache_data(show_spinner="A preparar variáveis diárias…")
def dados_diarios(_df):
    p = _df["Global_active_power"]
    dia = pd.DataFrame({
        "consumo": (p / 60).resample("D").sum(),
        "pot_max": p.resample("D").max(),
        "pot_std": p.resample("D").std().fillna(0.0),
        "sub1": _df["Sub_metering_1"].resample("D").sum() / 1000,
        "sub2": _df["Sub_metering_2"].resample("D").sum() / 1000,
        "sub3": _df["Sub_metering_3"].resample("D").sum() / 1000,
    })
    x = pd.DataFrame(index=dia.index)
    x["lag_1d_kwh"] = dia["consumo"]
    x["lag_2d_kwh"] = dia["consumo"].shift(1)
    x["mm_3d_kwh"] = dia["consumo"].rolling(3, min_periods=1).mean()
    x["pot_max_t_kw"] = dia["pot_max"]
    x["pot_std_t_kw"] = dia["pot_std"]
    x["sub3_t_kwh"] = dia["sub3"]
    x["sub123_ratio_t"] = ((dia["sub1"] + dia["sub2"] + dia["sub3"]) /
                           dia["consumo"].replace(0, np.nan)).fillna(0.0)
    x["alvo_fim_semana"] = ((x.index + pd.Timedelta(days=1)).dayofweek >= 5).astype(int)
    y = dia["consumo"].shift(-1).rename("y")
    base = pd.concat([x, y], axis=1).dropna()
    return base[VARS_PREVISAO], base["y"]


with tab3:
    st.subheader("Consumo previsto vs real para o dia seguinte")
    st.caption("Modelo: regressão linear com as oito variáveis estáveis da Parte III. "
               "Treina-se com os dias anteriores à data de corte e testa-se nos dias seguintes, sem usar o futuro.")
    X, y = dados_diarios(df)
    n = len(X)
    default_corte = X.index[int(n * 0.8)].date()
    corte = st.date_input("Início do período de teste", value=default_corte,
                          min_value=X.index[60].date(), max_value=X.index[-15].date(), key="corte")
    corte = pd.Timestamp(corte)
    treino, teste = X.index < corte, X.index >= corte
    if treino.sum() < 60 or teste.sum() < 14:
        st.info("Escolha uma data que deixe pelo menos 60 dias de treino e 14 dias de teste.")
    else:
        modelo = make_pipeline(StandardScaler(), LinearRegression())
        modelo.fit(X[treino], y[treino])
        previsto = pd.Series(modelo.predict(X[teste]), index=X[teste].index).clip(lower=0)
        real = y[teste]
        referencia = X.loc[teste, "lag_1d_kwh"]  # persistência: consumo de hoje como previsão de amanhã

        def metricas(p):
            return (np.sqrt(mean_squared_error(real, p)), mean_absolute_error(real, p), r2_score(real, p))

        rm, am, r2m = metricas(previsto)
        rb, ab, r2b = metricas(referencia)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Erro médio (MAE) do modelo", f"{pt(am, 2)} kWh", delta=f"{pt(am - ab, 2)} vs baseline",
                  delta_color="inverse")
        k2.metric("RMSE do modelo", f"{pt(rm, 2)} kWh", delta=f"{pt(rm - rb, 2)} vs baseline", delta_color="inverse")
        k3.metric("R² do modelo", pt(r2m, 2), delta=f"{pt(r2m - r2b, 2)} vs baseline")
        k4.metric("Dias de teste", int(teste.sum()))

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=real.index, y=real.values, name="Real", line=dict(color="#1f4e79", width=2)))
        fig.add_trace(go.Scatter(x=previsto.index, y=previsto.values, name="Previsto (regressão)",
                                 line=dict(color="#e6550d", width=1.8, dash="dash")))
        fig.add_trace(go.Scatter(x=referencia.index, y=referencia.values, name="Baseline (consumo de hoje)",
                                 line=dict(color="#9e9e9e", width=1.2, dash="dot")))
        fig.update_layout(title="Consumo diário (kWh) no período de teste", height=380,
                          hovermode="x unified", legend=dict(orientation="h", y=1.12), margin=dict(t=70))
        st.plotly_chart(fig, use_container_width=True)

        col_e, col_c = st.columns([1.2, 1])
        agrupar = col_e.radio("Erro absoluto agrupado por", ["Mês", "Dia da semana"], horizontal=True,
                              key="agrupar_erro")
        erro = (real - previsto).abs()
        if agrupar == "Mês":
            grupo = erro.groupby(erro.index.to_period("M").astype(str)).mean()
            titulo_x = "Mês"
        else:
            nomes = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
            grupo = erro.groupby(erro.index.dayofweek).mean()
            grupo.index = [nomes[i] for i in grupo.index]
            titulo_x = "Dia da semana"
        fig_e = px.bar(x=grupo.index, y=grupo.values, labels={"x": titulo_x, "y": "Erro absoluto médio (kWh)"},
                       title="Onde o modelo erra mais", height=320)
        fig_e.update_traces(marker_color="#1f4e79")
        col_e.plotly_chart(fig_e, use_container_width=True)

        coef = pd.Series(modelo.named_steps["linearregression"].coef_, index=VARS_PREVISAO)
        tabela = pd.DataFrame({"Variável": [NOMES_PREVISAO[v] for v in VARS_PREVISAO],
                               "Peso padronizado": coef.round(3).values})
        col_c.markdown("**Variáveis selecionadas e peso no modelo**")
        col_c.dataframe(tabela, hide_index=True, use_container_width=True)
        col_c.caption("Pesos sobre variáveis padronizadas: o sinal indica a direção e a magnitude indica a importância relativa.")

# ================================================================ 4 · MONITORIZAÇÃO
@st.cache_data(show_spinner="A calcular estatísticas em fluxo…")
def estatisticas_fluxo(_df, janela):
    x = _df["Global_active_power"]
    hist = x.shift(1)  # o z-score usa apenas minutos anteriores ao atual
    mu = hist.rolling(janela, min_periods=30).mean()
    sd = hist.rolling(janela, min_periods=30).std(ddof=1).clip(lower=0.05)
    return pd.DataFrame({
        "x": x,
        "welford_media": x.expanding().mean(),           # equivalente ao algoritmo de Welford
        "janela60": x.rolling(60, min_periods=1).mean(),
        "ewma60": x.ewm(span=60, adjust=False).mean(),
        "z": (x - mu) / sd,
    })


with tab4:
    st.subheader("Replay do fluxo e alarmes de anomalia")
    st.caption("Ajuste a janela e o limiar do z-score para ver o efeito na quantidade de alarmes.")
    c_dia, c_jan, c_lim = st.columns([1.2, 1, 1])
    dia_sel = c_dia.date_input("Dia a analisar", value=dmin + pd.Timedelta(days=int((dmax - dmin).days * 0.5)),
                               min_value=dmin, max_value=dmax, key="dia_fluxo")
    janela = c_jan.slider("Janela do z-score (min)", 30, 240, 120, step=30)
    limiar = c_lim.slider("Limiar |z|", 2.0, 8.0, 3.5, step=0.5)

    est = estatisticas_fluxo(df, janela)
    est["alarme"] = est["z"].abs() > limiar

    dia_ts = pd.Timestamp(dia_sel)
    dia_df = est.loc[dia_ts: dia_ts + pd.Timedelta(hours=23, minutes=59)]
    alarmes_dia = int(dia_df["alarme"].sum())
    alarmes_dia_medio = est["alarme"].resample("D").sum().mean()

    k1, k2, k3 = st.columns(3)
    k1.metric("Alarmes no dia escolhido", alarmes_dia)
    k2.metric("Média de alarmes por dia (janela toda)", pt(alarmes_dia_medio, 1))
    k3.metric("Minutos com alarme (janela toda)", f"{pt(100 * est['alarme'].mean(), 2)} %")

    if dia_df.empty:
        st.info("Não há dados para o dia escolhido.")
    else:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
        fig.add_trace(go.Scatter(x=dia_df.index, y=dia_df["x"], name="Leitura ao minuto",
                                 line=dict(color="#9ecae1", width=1)), 1, 1)
        fig.add_trace(go.Scatter(x=dia_df.index, y=dia_df["janela60"], name="Janela 60 min",
                                 line=dict(color="#e6550d", width=2)), 1, 1)
        fig.add_trace(go.Scatter(x=dia_df.index, y=dia_df["ewma60"], name="EWMA (span 60)",
                                 line=dict(color="#31a354", width=2, dash="dash")), 1, 1)
        fig.add_trace(go.Scatter(x=dia_df.index, y=dia_df["welford_media"], name="Média global (Welford)",
                                 line=dict(color="#d62728", width=1.2, dash="dot")), 1, 1)
        pts = dia_df[dia_df["alarme"]]
        fig.add_trace(go.Scatter(x=pts.index, y=pts["x"], mode="markers", name="Alarme",
                                 marker=dict(color="red", size=8)), 1, 1)
        fig.add_trace(go.Scatter(x=dia_df.index, y=dia_df["z"], name="z-score",
                                 line=dict(color="#7b4fb0", width=1.2)), 2, 1)
        fig.add_hline(y=limiar, line=dict(color="red", dash="dash"), row=2, col=1)
        fig.add_hline(y=-limiar, line=dict(color="red", dash="dash"), row=2, col=1)
        fig.update_yaxes(title_text="kW", row=1, col=1)
        fig.update_yaxes(title_text="z", row=2, col=1)
        fig.update_layout(height=520, hovermode="x unified", legend=dict(orientation="h", y=1.1),
                          margin=dict(t=60))
        st.plotly_chart(fig, use_container_width=True)

    contagem = est["alarme"].resample("D").sum()
    fig_c = px.bar(x=contagem.index, y=contagem.values, labels={"x": "Dia", "y": "Alarmes"},
                   title="Alarmes por dia com a configuração atual", height=260)
    fig_c.update_traces(marker_color="#d62728")
    st.plotly_chart(fig_c, use_container_width=True)

    with st.expander("Notas sobre este painel"):
        st.markdown(
            "- Os alarmes são sinalizados quando o z-score em janela ultrapassa o limiar. Ainda não foram "
            "rotulados manualmente, por isso o painel mostra quantidade e não precisão.\n"
            "- O detetor ADWIN de drift não está incluído neste painel.\n"
            "- O z-score usa apenas minutos anteriores ao atual, para não usar o futuro."
        )
