import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

def download_and_prepare_data(ticker, start_date, end_date, p):
    data = yf.download(ticker, start=start_date, end=end_date, multi_level_index=False, auto_adjust=False)
    data['return'] = data['Adj Close'].pct_change(p)
    data['target'] = data['return'].shift(-p)
    data['MA'] = data['Adj Close'].rolling(52).mean()
    data['RSL'] = (data['Adj Close'] / data['MA'] - 1)
    return data.dropna()

def classify_change(x, limite_superior, limite_inferior):
    if x > limite_superior:
        return 'Aumento'
    elif x < limite_inferior:
        return 'Redução'
    else:
        return 'Estável'

def calculate_transition_matrix(data_train, estados, limite_superior, limite_inferior):
    data_train = data_train.copy()
    data_train['Class'] = data_train['return'].apply(lambda x: classify_change(x, limite_superior, limite_inferior))
    transicao = {estado: {e: 0 for e in estados} for estado in estados}

    for i in range(1, len(data_train)):
        estado_atual = data_train['Class'].iloc[i-1]
        proximo_estado = data_train['Class'].iloc[i]
        if estado_atual in transicao and proximo_estado in transicao[estado_atual]:
            transicao[estado_atual][proximo_estado] += 1

    for estado_atual, transicoes in transicao.items():
        total = sum(transicoes.values())
        if total > 0:
            for estado in estados:
                transicao[estado_atual][estado] /= total
    return transicao

def calculate_markov_probability(data, transicao, limite_superior, limite_inferior):
    data = data.copy()
    data['Class'] = data['return'].apply(lambda x: classify_change(x, limite_superior, limite_inferior))
    data['Previous_Class'] = data['Class'].shift(1)

    prob_map = {
        (prev, curr): transicao.get(prev, {}).get(curr, 0)
        for prev in transicao for curr in transicao[prev]
    }
    
    data['M_prob'] = [prob_map.get(states, 0) for states in zip(data['Previous_Class'], data['Class'])]
    
    return data.drop(columns=['Previous_Class'])


def plot_markov_chains(data, ticker):
    price = data['Adj Close']
    cls = data['Class']

    y_up = np.where(cls == 'Aumento', price, np.nan)
    y_neutral = np.where(cls == 'Estável', price, np.nan)
    y_down = np.where(cls == 'Redução', price, np.nan)

    fig = go.Figure()

    fig.add_trace(go.Scatter(x = data.index, y = price, mode = 'lines', line = dict(color = 'grey', width = 2), name = ticker))
    fig.add_trace(go.Scatter(x=data.index, y=y_up, mode='lines', line=dict(color='green', width=2), name='Tendencia de Alta'))
    fig.add_trace(go.Scatter(x=data.index, y=y_neutral, mode='lines', line=dict(color='blue', width=2), name='Reversão a Média'))
    fig.add_trace(go.Scatter(x=data.index, y=y_down, mode='lines', line=dict(color='red', width=2), name='Tendencia de Queda'))

    fig.update_layout(title='Markov Chains', xaxis_title='Data', yaxis_title='Preço de Fechamento', legend_title='Sinal', template='plotly_dark')
    return fig

def split_data_periods(data, train_start_year, test_year):
    train_start = f"{train_start_year}-01-01"
    train_end = f"{int(test_year)-1}-12-31"
    
    test_start = f"{test_year}-01-01"
    test_end = f"{test_year}-12-31"
    
    train_data = data.loc[train_start:train_end]
    test_data = data.loc[test_start:test_end]
    
    return train_data, test_data

def calculate_accuracy(test_data, transicao, limite_superior, limite_inferior):
    test_data = test_data.copy()
    correct_predictions = 0
    total_predictions = 0

    test_data['Class'] = test_data['return'].apply(lambda x: classify_change(x, limite_superior, limite_inferior))
    
    for i in range(1, len(test_data)):
        current_state = test_data['Class'].iloc[i]
        prev_state = test_data['Class'].iloc[i-1]
        
        if prev_state in transicao:
            predicted_state = max(transicao[prev_state].items(), key=lambda x: x[1])[0]
            if predicted_state == current_state:
                correct_predictions += 1
            total_predictions += 1
    
    return correct_predictions / total_predictions if total_predictions > 0 else 0

def run_markov_model(ticker, start_data_date, end_data_date, p, limite_superior, limite_inferior, year_train, year_test):
    data = download_and_prepare_data(ticker, start_data_date, end_data_date, p)
    data_train, data_test = split_data_periods(data, year_train, year_test)
    
    estados = ['Aumento', 'Estável', 'Redução']
    transicao = calculate_transition_matrix(data_train, estados, limite_superior, limite_inferior)
    
    data_with_prob = calculate_markov_probability(data.copy(), transicao, limite_superior, limite_inferior)
    
    test_accuracy = calculate_accuracy(data_test.copy(), transicao, limite_superior, limite_inferior)

    fig = plot_markov_chains(data_with_prob, ticker)
    
    return fig, transicao, test_accuracy

def get_performance_metrics(money_series, market_money_series, investment):
    total_return = (money_series.iloc[-1] - investment) / investment
    market_return = (market_money_series.iloc[-1] - investment) / investment
    
    returns_series = money_series.pct_change().dropna()
    sharpe = (returns_series.mean() / (returns_series.std() + 1e-9)) * np.sqrt(252)
    
    max_drawdown = (money_series / money_series.cummax() - 1).min()
    
    return {
        'Final Portfolio Value': f"${money_series.iloc[-1]:,.2f}",
        'Total Return': f"{total_return:.2%}",
        'Market Return (B&H)': f"{market_return:.2%}",
        'Sharpe Ratio': f"{sharpe:.2f}",
        'Max Drawdown': f"{max_drawdown:.2%}"
    }

def calculate_backtest_returns_optimized(data, investment):
    data = data.copy()
    data['Position'] = np.where(data['Class'] == 'Aumento', 1, 0)
    data['Position'] = data['Position'].shift(1).fillna(0)
    data['Daily_Return'] = data['Adj Close'].pct_change().fillna(0)
    data['Strategy_Return'] = data['Position'] * data['Daily_Return']
    
    data['Money'] = investment * (1 + data['Strategy_Return']).cumprod()
    data['Market_Money'] = investment * (1 + data['Daily_Return']).cumprod()
    
    metrics = get_performance_metrics(data['Money'], data['Market_Money'], investment)
    return data, metrics

def calculate_backtest_returns_long_short(data, investment):
    data = data.copy()
    data['Position'] = np.where(data['Class'] == 'Aumento', 1, np.where(data['Class'] == 'Redução', -1, 0))
    data['Position'] = data['Position'].shift(1).fillna(0)
    data['Daily_Return'] = data['Adj Close'].pct_change().fillna(0)
    
    data['Strategy_Return'] = data['Position'] * data['Daily_Return']
    
    data['Money'] = investment * (1 + data['Strategy_Return']).cumprod()
    data['Market_Money'] = investment * (1 + data['Daily_Return']).cumprod()
    
    metrics = get_performance_metrics(data['Money'], data['Market_Money'], investment)
    return data, metrics

st.title("Markov Chains in Finance Research")

tickers = {
    "Bitcoin": "BTC-USD",
    "S&P 500": "^GSPC",
    "Ibovespa": "^BVSP",
    "USD/BRL": "BRL=X"
}

tab1, tab2, tab3, tab4 = st.tabs([
    "Research",
    "Walk-forward Analysis",
    "Backtest",
    "Sobre"
])


with tab1:
    st.header("Research")
    col1, col2 = st.columns(2)
    with col1:
        ticker = st.selectbox("Selecione o ativo:", tickers.keys(), key='ticker_tab1')
        janela = st.slider("Selecione a janela de tempo p (em dias):", 1, 60, 15, key='janela_tab1')
        limite_sup = st.slider("Selecione o limite superior:", 0.0, 1.0, 0.1, key='lim_sup_tab1')
        limite_inf = st.slider("Selecione o limite inferior:", -1.0, 0.0, -0.1, key='lim_inf_tab1')
    with col2:
        start = st.date_input("Data de Início", value=pd.to_datetime("2018-01-01"), min_value=pd.to_datetime("2010-01-01"), max_value=pd.to_datetime("today"), key='start_tab1')
        end = st.date_input("Data de Fim", value=pd.to_datetime("today"), min_value=pd.to_datetime("2010-01-01"), max_value=pd.to_datetime("today"), key='end_tab1')
        year_train = st.slider("Ano de Início do Treinamento:", 2010, 2024, 2018, key='train_tab1')
        year_test = st.slider("Ano de Teste:", 2011, 2025, 2023, key='test_tab1')
    
    if st.checkbox("Gerar Análise"):
        try:
            fig, transicao, test_accuracy = run_markov_model(
                ticker=tickers[ticker], start_data_date=start, end_data_date=end, p=janela,
                limite_superior=limite_sup, limite_inferior=limite_inf,
                year_train=str(year_train), year_test=str(year_test)
            )
            st.plotly_chart(fig)
            st.write("Probabilidades de mudança de estado (%):")
            df_transicao = pd.DataFrame(transicao).mul(100)
            st.dataframe(df_transicao.style.format("{:.1f}%"))
            st.write(f"Acurácia no período de teste ({year_test}): **{test_accuracy:.2%}**")
        except Exception as e:
            st.error(f"Ocorreu um erro ao gerar a análise: {e}")

with tab2:
    st.header("Walk-forward Analysis")
    st.warning("🚧 Em desenvolvimento...")

with tab3:
    st.header("Backtest Analysis")
    
    strategy_type = st.radio(
        "Selecione o tipo de Estratégia",
        ["Markov Chain Long-Only", "Markov Chain Long-Short", "Mean Reversion Comparison"],
        key="strategy_type_tab3",
        horizontal=True
    )
    
    col1, col2 = st.columns(2)
    with col1:
        ticker_bt = st.selectbox("Selecione o Ativo:", tickers.keys(), key='ticker_select_tab3')
        janela_bt = st.slider("Janela de Tempo (dias):", 1, 60, 15, key='window_slider_tab3')
        investment = st.number_input("Capital Inicial ($):", min_value=1000, value=100000, step=1000, key='investment_input_tab3')
    with col2:
        limite_sup_bt = st.slider("Limite Superior:", 0.0, 1.0, 0.1, key='upper_limit_tab3')
        limite_inf_bt = st.slider("Limite Inferior:", -1.0, 0.0, -0.1, key='lower_limit_tab3')
        custo_op = st.number_input("Custo Operacional (%):", min_value=0.0, value=0.1, step=0.05, key='cost_input_tab3')
    
    start_bt = st.date_input("Data de Início do Backtest", value=pd.to_datetime("2020-01-01"), min_value=pd.to_datetime("2010-01-01"), max_value=pd.to_datetime("today"), key='start_date_tab3')
    
    if st.button("Executar Backtest", key='run_button_tab3'):
        try:
            with st.spinner('Calculando...'):
                data = download_and_prepare_data(tickers[ticker_bt], start_bt, pd.to_datetime("today"), janela_bt)
                data['Class'] = data['return'].apply(lambda x: classify_change(x, limite_sup_bt, limite_inf_bt))
                
                fig = go.Figure()
                
                if strategy_type == "Markov Chain Long-Only":
                    backtest_data, metrics = calculate_backtest_returns_optimized(data, investment)
                    fig.add_trace(go.Scatter(x=backtest_data.index, y=backtest_data['Market_Money'], name='Buy & Hold', line=dict(color='grey')))
                    fig.add_trace(go.Scatter(x=backtest_data.index, y=backtest_data['Money'], name='Markov Long-Only', line=dict(color='green')))
                
                elif strategy_type == "Markov Chain Long-Short":
                    backtest_data, metrics = calculate_backtest_returns_long_short(data, investment)
                    fig.add_trace(go.Scatter(x=backtest_data.index, y=backtest_data['Market_Money'], name='Buy & Hold', line=dict(color='grey')))
                    fig.add_trace(go.Scatter(x=backtest_data.index, y=backtest_data['Money'], name='Markov Long-Short', line=dict(color='purple')))
                
                else:  # Mean Reversion Comparison
                    data = data.copy()
                    data['Daily_Return'] = data['Adj Close'].pct_change().fillna(0)
                    data['Previous_Class'] = data['Class'].shift(1)
                    
                    # --- LÓGICA SEM LOOK-AHEAD BIAS ---
                    # Estratégia Markov
                    cost = custo_op / 100.0
                    pos_markov = np.select(
                        [
                            (data["Class"] == "Redução") & (data["Previous_Class"] == "Estável"), # Correção de 'Diminuição'
                            (data["Class"] == "Aumento") & (data["Previous_Class"] == "Estável")
                        ],
                        [1, -1], # Compra na queda, vende na alta (Reversão)
                        default=0
                    ).astype(float)
                    pos_markov = pd.Series(pos_markov, index=data.index).shift(1).fillna(0)
                    trades_markov = (pos_markov != pos_markov.shift(1).fillna(0))
                    data['Markov_Return'] = (pos_markov * data['Daily_Return']) - (trades_markov * cost)
                    
                    pos_simple = np.select(
                        [data["return"] < limite_inf_bt, data["return"] > limite_sup_bt],
                        [1, -1],
                        default=0
                    ).astype(float)
                    pos_simple = pd.Series(pos_simple, index=data.index).shift(1).fillna(0)
                    trades_simple = (pos_simple != pos_simple.shift(1).fillna(0))
                    data['Reversion_Return'] = (pos_simple * data['Daily_Return']) - (trades_simple * cost)

                    data['Markov_Money'] = investment * (1 + data['Markov_Return']).cumprod()
                    data['Reversion_Money'] = investment * (1 + data['Reversion_Return']).cumprod()
                    
                    fig.add_trace(go.Scatter(x=data.index, y=data['Markov_Money'], name='Markov Reversion', line=dict(color='green')))
                    fig.add_trace(go.Scatter(x=data.index, y=data['Reversion_Money'], name='Simple Reversion', line=dict(color='blue')))
                    
                    metrics = {
                        'Final Value Markov': f"${data['Markov_Money'].iloc[-1]:,.2f}",
                        'Final Value Reversion': f"${data['Reversion_Money'].iloc[-1]:,.2f}",
                        'Return Markov': f"{(data['Markov_Money'].iloc[-1]/investment - 1):.2%}",
                        'Return Reversion': f"{(data['Reversion_Money'].iloc[-1]/investment - 1):.2%}"
                    }

                fig.update_layout(title='Evolução do Capital ao Longo do Tempo', xaxis_title='Data', yaxis_title='Capital ($)', template='plotly_dark', height=500)
                st.plotly_chart(fig, use_container_width=True)
                
                st.subheader("Métricas de Performance")
                metrics_df = pd.DataFrame.from_dict(metrics, orient='index', columns=['Valor'])
                st.table(metrics_df)
                
        except Exception as e:
            st.error(f"Ocorreu um erro: {str(e)}")
            st.exception(e)

with tab4:
    st.header("Sobre")
    st.info("Aplicação desenvolvida para pesquisa de Cadeias de Markov no mercado financeiro.")
    st.write("As cadeias de Markov são um processo estocástico no qual o estado seguinte do sistema apenas depende do estado atual, e não dos estados anteriores. No contexto financeiro, isso pode ser usado para modelar a probabilidade de mudanças nos preços dos ativos com base em seu comportamento passado recente.")
    st.write("Por exemplo, se um ativo está em uma tendência de alta, a cadeia de Markov pode ajudar a prever a probabilidade de ele continuar subindo, estabilizar ou começar a cair, com base nas transições observadas em dados históricos.")

    st.write("Caso deseje, clique no botão abaixo para receber sinais do modelo diretamente no seu email.")