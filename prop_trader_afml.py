#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🏆 AFML Prop Trader - Professional Quantitative Model for FTMO Challenge
--------------------------------------------------------------------------------
Asset: XAUUSD (Gold)
Core Strategy: Volatility-Targeted Mean Reversion & Trend Following (MAD Z-Score)
Risk Engine: Robert Carver's Volatility-Based Position Sizing (1% Risk per Trade)
Labeling & Expiration: Marcos López de Prado's Triple-Barrier Method
Drawdown Protection: Strict Daily ($400) & Total ($800) Loss Emergency Kill-Switches
State Persistence: JSON-backed Local State Reconciliation
--------------------------------------------------------------------------------
"""

import os
import sys
import json
import time
import urllib.request
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5
import numpy as np

# Forza la codifica UTF-8 per l'output in console Windows per evitare crash con emoji
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ==============================================================================
# CONFIGURAZIONE GLOBALE E PARAMETRI OPERATIVI
# ==============================================================================
MT5_LOGIN = 1513562873
MT5_PASSWORD = "REDACTED_GENERIC_PW"
ALT_PASSWORD = "REDACTED_GENERIC_PW"
MT5_SERVER = "FTMO-Demo"

SYMBOL = "XAUUSD"                   # Simbolo principale
MAGIC_NUMBER = 777168               # Magic Number unico per il modello AFML
INITIAL_BALANCE = 10000.0           # Saldo iniziale del conto Challenge

# Parametri di Gestione del Rischio (Volatility Targeting & Drawdown)
RISK_PER_TRADE_USD = 100.0          # Rischio fisso per trade (1% del capitale)
DAILY_KILLSWITCH_USD = 400.0        # Soglia blocco giornaliero (4% vs limite FTMO 5%)
TOTAL_KILLSWITCH_USD = 800.0        # Soglia blocco totale (8% vs limite FTMO 10%)

# Parametri della Strategia e Barriere
TIMEFRAME = mt5.TIMEFRAME_H1        # Timeframe operativo H1 per stabilità statistica
MAD_WINDOW = 20                     # Finestra di calcolo Z-Score MAD
SMA_FILTER_PERIOD = 50              # Periodo SMA per identificazione trend di fondo
Z_THRESHOLD = 1.6                   # Soglia Z-Score stazionaria per segnali forti

# Parametri Triple-Barrier
SL_ATR_MULT = 2.5                   # Moltiplicatore ATR per Stop Loss (Barriera 2)
TP_ATR_MULT = 4.0                   # Moltiplicatore ATR per Take Profit (Barriera 1)
TIME_BARRIER_HOURS = 4.0            # Barriera verticale (4 ore / 240 minuti max detenzione)

# Telegram Notifications
TELEGRAM_TOKEN = "REDACTED_TELEGRAM_BOT"
TELEGRAM_CHAT_ID = "715100445"

STATE_FILE = "data/prop_trader_state.json"

# ==============================================================================
# SISTEMA NOTIFICHE TELEGRAM
# ==============================================================================
def send_telegram_message(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    data = json.dumps({
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }).encode('utf-8')
    req = urllib.request.Request(
        url, 
        data=data, 
        headers={'Content-Type': 'application/json'}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status == 200
    except Exception as e:
        print(f"[WARN] Notifica Telegram fallita: {e}")
        return False

# ==============================================================================
# GESTIONE STATO PERSISTENTE
# ==============================================================================
def load_state():
    default_state = {
        "last_updated": "",
        "daily_date": "",
        "daily_pnl": 0.0,
        "daily_trades_count": 0,
        "day_start_balance": None,
        "killswitch_active": False,
        "active_tickets": []
    }
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    if not os.path.exists(STATE_FILE):
        save_state(default_state)
        return default_state
    try:
        with open(STATE_FILE, 'r', encoding='utf-8') as f:
            state = json.load(f)
            # Reset giornaliero
            today_str = datetime.now().strftime("%Y-%m-%d")
            if state.get("daily_date") != today_str:
                state["daily_date"] = today_str
                state["daily_pnl"] = 0.0
                state["daily_trades_count"] = 0
                state["killswitch_active"] = False
                # Verrà ricalcolato all'avvio sul saldo corrente
                state["day_start_balance"] = None
                save_state(state)
            return state
    except Exception as e:
        print(f"[WARN] Errore caricamento stato locale: {e}. Uso predefinito.")
        return default_state

def save_state(state):
    try:
        state["last_updated"] = datetime.now().isoformat()
        with open(STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=4)
    except Exception as e:
        print(f"[ERROR] Impossibile salvare lo stato locale: {e}")

# ==============================================================================
# FUNZIONI QUANTITATIVE AUSILIARIE (FFD, LZ, WINSORIZATION, EMA)
# ==============================================================================
def get_ffd_weights(d, size, threshold=1e-3):
    w = [1.0]
    for k in range(1, size):
        w_k = -w[-1] / k * (d - k + 1)
        w.append(w_k)
    w = np.array(w)
    abs_w = np.abs(w)
    indices = np.where(abs_w > threshold)[0]
    if len(indices) > 0:
        max_idx = indices[-1] + 1
        w = w[:max_idx]
    return w

def fractionally_differentiate(series, d, threshold=1e-3):
    w = get_ffd_weights(d, len(series), threshold)
    w_len = len(w)
    if len(series) < w_len:
        return series
    res = np.zeros(len(series))
    for i in range(w_len - 1, len(series)):
        res[i] = np.dot(w, series[i - w_len + 1 : i + 1][::-1])
    res[:w_len - 1] = res[w_len - 1]
    return res

def lempel_ziv_complexity(binary_str):
    n = len(binary_str)
    if n == 0:
        return 0
    i = 1
    c = 1
    v = 1
    while i + v <= n:
        sub = binary_str[i : i + v]
        source = binary_str[0 : i + v - 1]
        if sub in source:
            v += 1
        else:
            c += 1
            i += v
            v = 1
    return c

def lempel_ziv_entropy(series):
    diffs = np.diff(series)
    binary_seq = "".join(['1' if x > 0 else '0' for x in diffs])
    n = len(binary_seq)
    if n < 10:
        return 0.5
    c = lempel_ziv_complexity(binary_seq)
    lz_entropy = (c * np.log2(n)) / n
    return lz_entropy

def winsorize_series(series, limit_mad=3.0):
    median = np.median(series)
    mad = np.median(np.abs(series - median))
    threshold = mad * 1.4826 * limit_mad if mad > 0 else 1e-6
    return np.clip(series, median - threshold, median + threshold)

def calculate_ema(series, period):
    ema = np.zeros(len(series))
    ema[0] = series[0]
    alpha = 2.0 / (period + 1)
    for i in range(1, len(series)):
        ema[i] = alpha * series[i] + (1 - alpha) * ema[i-1]
    return ema

# ==============================================================================
# CALCOLO INDICATORI QUANTITATIVI E STAZIONARIETÀ
# ==============================================================================
def calculate_indicators():
    # Scarica le ultime 300 candele H1 per calcolare EMA a lungo termine e FFD
    rates = None
    for attempt in range(10):
        rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 300)
        if rates is not None and len(rates) >= 200:
            break
        time.sleep(1.0)
        
    if rates is None or len(rates) < 200:
        print(f"[ERROR] Impossibile recuperare candele storiche sufficienti per {SYMBOL} da MT5.")
        return None
        
    closes = np.array([r['close'] for r in rates], dtype=float)
    highs = np.array([r['high'] for r in rates], dtype=float)
    lows = np.array([r['low'] for r in rates], dtype=float)
    
    # 1. Applicazione Winsorizzazione per tagliare gli outlier (Nassim Taleb)
    clean_closes = winsorize_series(closes, limit_mad=3.0)
    
    # 2. Differenziazione Frazionaria FFD (López de Prado, Cap. 5)
    ffd_closes = fractionally_differentiate(clean_closes, d=0.45, threshold=1e-3)
    
    # 3. Z-Score Robusto basato su MAD applicato alla serie stazionaria FFD
    window = ffd_closes[-MAD_WINDOW:]
    median = np.median(window)
    mad = np.median(np.abs(window - median))
    std_mad = mad * 1.4826 if mad > 0 else 1e-6
    z_score = (ffd_closes[-1] - median) / std_mad
    
    # 4. Calcolo ATR 14
    tr_list = []
    for i in range(len(rates) - 15, len(rates)):
        h = highs[i]
        l = lows[i]
        pc = closes[i-1]
        tr = max(h - l, abs(h - pc), abs(l - pc))
        tr_list.append(tr)
    atr_14 = np.mean(tr_list[-14:])
    atr_val = atr_14 if atr_14 > 0 else (closes[-1] * 0.001)
    
    # 5. Multi-Horizon Trend Score (Robert Carver)
    ema_8 = calculate_ema(clean_closes, 8)
    ema_32 = calculate_ema(clean_closes, 32)
    ema_16 = calculate_ema(clean_closes, 16)
    ema_64 = calculate_ema(clean_closes, 64)
    ema_128 = calculate_ema(clean_closes, 128)
    
    score_1 = np.tanh((ema_8[-1] - ema_32[-1]) / (1.5 * atr_val))
    score_2 = np.tanh((ema_16[-1] - ema_64[-1]) / (2.0 * atr_val))
    score_3 = np.tanh((ema_32[-1] - ema_128[-1]) / (3.0 * atr_val))
    trend_score = (score_1 + score_2 + score_3) / 3.0
    
    # 6. Filtro di Entropia Lempel-Ziv (López de Prado, Cap. 18)
    entropy = lempel_ziv_entropy(clean_closes)
    
    # 7. Donchian Channel per Trend Following
    upper_channel = np.max(highs[-21:-1])
    lower_channel = np.min(lows[-21:-1])
    
    return {
        "price": closes[-1],
        "z_score": z_score,
        "trend_score": trend_score,
        "entropy": entropy,
        "atr": atr_val,
        "upper_channel": upper_channel,
        "lower_channel": lower_channel
    }

# ==============================================================================
# CONTROLLO DRAWDOWN E CHIUSURA DI EMERGENZA
# ==============================================================================
def check_drawdown_killswitch(state):
    acct = mt5.account_info()
    if acct is None:
        return True # Blocca se non possiamo interrogare il conto
        
    if state["day_start_balance"] is None:
        state["day_start_balance"] = acct.balance
        save_state(state)
        
    day_start_balance = state["day_start_balance"]
    current_equity = acct.equity
    
    # Calcolo perdite correnti (realizzate + fluttuanti)
    daily_drawdown = day_start_balance - current_equity
    total_loss = INITIAL_BALANCE - current_equity
    
    # 1. Kill-Switch Giornaliero
    if daily_drawdown >= DAILY_KILLSWITCH_USD:
        print(f"\n🚨 [ALERT] KILL-SWITCH GIORNALIERO ATTIVATO! Perdita: ${daily_drawdown:.2f}")
        close_all_positions()
        state["killswitch_active"] = True
        save_state(state)
        
        msg = (
            f"🚨 <b>FTMO KILL-SWITCH GIORNALIERO!</b> 🚨\n"
            f"• Perdita odierna: <code>${daily_drawdown:.2f}</code> (Limite: ${DAILY_KILLSWITCH_USD:.2f})\n"
            f"• Equity corrente: <code>${current_equity:.2f}</code>\n"
            f"• Tutte le posizioni sono state liquidate immediatamente.\n"
            f"• Trading disabilitato fino a domani."
        )
        send_telegram_message(msg)
        return True
        
    # 2. Kill-Switch Totale
    if total_loss >= TOTAL_KILLSWITCH_USD:
        print(f"\n🚨 [ALERT] KILL-SWITCH TOTALE ATTIVATO! Perdita totale: ${total_loss:.2f}")
        close_all_positions()
        state["killswitch_active"] = True
        save_state(state)
        
        msg = (
            f"🚨 <b>FTMO KILL-SWITCH TOTALE!</b> 🚨\n"
            f"• Perdita complessiva: <code>${total_loss:.2f}</code> (Limite: ${TOTAL_KILLSWITCH_USD:.2f})\n"
            f"• Equity corrente: <code>${current_equity:.2f}</code>\n"
            f"• Bot arrestato definitivamente per preservare il capitale."
        )
        send_telegram_message(msg)
        return True
        
    return False

def close_all_positions():
    positions = mt5.positions_get(magic=MAGIC_NUMBER)
    if not positions:
        return
        
    for pos in positions:
        tick = mt5.symbol_info_tick(pos.symbol)
        if tick is None:
            continue
            
        trade_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
        price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
        
        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": pos.symbol,
            "volume": pos.volume,
            "type": trade_type,
            "position": pos.ticket,
            "price": price,
            "deviation": 20,
            "magic": MAGIC_NUMBER,
            "comment": "EMERGENCY LIQUIDATION",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC
        }
        res = mt5.order_send(req)
        if res.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"[ERROR] Impossibile chiudere posizione {pos.ticket}: {res.comment}")
        else:
            print(f"[OK] Chiusa posizione {pos.ticket} su {pos.symbol}.")

# ==============================================================================
# GESTIONE BARRIERA TEMPORALE (TRIPLE-BARRIER VERTICAL LIMIT)
# ==============================================================================
def check_time_barrier():
    positions = mt5.positions_get(magic=MAGIC_NUMBER)
    if not positions:
        return
        
    now_ts = time.time()
    max_duration_seconds = TIME_BARRIER_HOURS * 3600.0
    
    for pos in positions:
        duration = now_ts - pos.time
        if duration >= max_duration_seconds:
            print(f"\n[TIME BARRIER] Expiration raggiunta per Ticket {pos.ticket} ({pos.symbol}). Tempo trascorso: {duration/3600:.2f} ore.")
            # Chiusura immediata della posizione per barriera temporale
            tick = mt5.symbol_info_tick(pos.symbol)
            if tick is None:
                continue
                
            trade_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
            price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
            
            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": pos.symbol,
                "volume": pos.volume,
                "type": trade_type,
                "position": pos.ticket,
                "price": price,
                "deviation": 20,
                "magic": MAGIC_NUMBER,
                "comment": "TIME BARRIER EXPIRY",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC
            }
            res = mt5.order_send(req)
            if res.retcode == mt5.TRADE_RETCODE_DONE:
                print(f"[OK] Chiusa per barriera temporale: Ticket {pos.ticket}")
                send_telegram_message(f"🕐 <b>Barriera Temporale Raggiunta!</b>\n• Asset: <code>{pos.symbol}</code>\n• Ticket: <code>{pos.ticket}</code>\n• Posizione chiusa dopo {TIME_BARRIER_HOURS} ore.")

# ==============================================================================
# INIZIALIZZAZIONE METATRADER 5
# ==============================================================================
def initialize_mt5():
    mt5_path = r"C:\Program Files\MetaTrader 5\terminal64.exe"
    initialized = False
    
    if os.path.exists(mt5_path):
        print(f"[INFO] Avvio di MetaTrader 5 da: {mt5_path}")
        initialized = mt5.initialize(path=mt5_path, login=MT5_LOGIN, password=MT5_PASSWORD, server=MT5_SERVER)
        if not initialized and ALT_PASSWORD:
            initialized = mt5.initialize(path=mt5_path, login=MT5_LOGIN, password=ALT_PASSWORD, server=MT5_SERVER)
            
    if not initialized:
        # Fallback se già aperto o percorso non standard
        initialized = mt5.initialize(login=MT5_LOGIN, password=MT5_PASSWORD, server=MT5_SERVER)
        if not initialized and ALT_PASSWORD:
            initialized = mt5.initialize(login=MT5_LOGIN, password=ALT_PASSWORD, server=MT5_SERVER)
            
    return initialized

# ==============================================================================
# MAIN ENGINE LOOP
# ==============================================================================
def run_prop_trader():
    if not initialize_mt5():
        print("[ERROR] Impossibile connettersi a MetaTrader 5.")
        print("👉 Soluzione: Apri il programma desktop 'MetaTrader 5' e assicurati che le credenziali siano corrette.")
        return
        
    print("\n" + "="*80)
    print("🏆 AFML VOLATILITY-TARGETED PROP TRADER CARICATO")
    print("="*80)
    
    acct = mt5.account_info()
    if acct is None:
        print("[ERROR] Impossibile connettersi al conto demo di test.")
        mt5.shutdown()
        return
        
    print(f"- Conto Connesso: {acct.login} (Broker: {acct.company})")
    print(f"- Saldo Corrente: ${acct.balance:,.2f}  |  Equity: ${acct.equity:,.2f}")
    
    # Abilita l'asset nel Market Watch
    mt5.symbol_select(SYMBOL, True)
    
    # Pausa di sincronizzazione server
    print("[INFO] Sincronizzazione dati storici ed asset per 5 secondi...")
    time.sleep(5)
    
    state = load_state()
    
    # Sincronizza posizioni reali sul conto con lo stato locale
    active_positions = mt5.positions_get(magic=MAGIC_NUMBER)
    state["active_tickets"] = [p.ticket for p in active_positions] if active_positions else []
    save_state(state)
    
    # Notifica di startup
    msg_startup = (
        f"🏆 <b>AFML Prop Trader Avviato!</b>\n"
        f"• Conto: <code>{acct.login}</code>\n"
        f"• Asset Attivo: <code>{SYMBOL}</code>\n"
        f"• Rischio per Trade: <code>${RISK_PER_TRADE_USD:.2f} (1%)</code>\n"
        f"• Daily Max Loss: <code>${DAILY_KILLSWITCH_USD:.2f}</code>\n"
        f"• Total Max Loss: <code>${TOTAL_KILLSWITCH_USD:.2f}</code>"
    )
    send_telegram_message(msg_startup)
    
    try:
        while True:
            # 1. Ricarica lo stato
            state = load_state()
            
            # 2. Controllo Drawdown Kill-Switch
            if check_drawdown_killswitch(state):
                # Se il kill-switch è attivo, sospende il loop per 10 minuti
                time.sleep(600)
                continue
                
            if state.get("killswitch_active", False):
                time.sleep(60)
                continue
                
            # 3. Gestione Barriera Temporale (Triple-Barrier Vertical Expiration)
            check_time_barrier()
            
            # 4. Calcola Indicatori Quantitativi
            indicators = calculate_indicators()
            if indicators is None:
                time.sleep(15)
                continue
                
            price = indicators["price"]
            z_score = indicators["z_score"]
            trend_score = indicators["trend_score"]
            entropy = indicators["entropy"]
            atr = indicators["atr"]
            upper_channel = indicators["upper_channel"]
            lower_channel = indicators["lower_channel"]
            
            # Recupera informazioni sui tick e spread in tempo reale
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                time.sleep(10)
                continue
            spread = tick.ask - tick.bid
            spread_limit = 0.20 * atr
            
            # 5. Riconciliazione posizioni chiuse per aggiornamento PnL dello stato
            positions = mt5.positions_get(magic=MAGIC_NUMBER)
            current_tickets = [p.ticket for p in positions] if positions else []
            
            for t in list(state["active_tickets"]):
                if t not in current_tickets:
                    # Posizione chiusa su MT5 (SL/TP o barriera)
                    time.sleep(1.0)
                    history = mt5.history_deals_get(position=t)
                    trade_pnl = 0.0
                    if history:
                        for deal in history:
                            if deal.entry in [mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY]:
                                trade_pnl += deal.profit + deal.commission + deal.swap
                                
                    # Notifica chiusura
                    msg_close = (
                        f"📊 <b>Posizione Chiusa (SL/TP/Time)</b>\n"
                        f"• Ticket: <code>{t}</code>\n"
                        f"• PnL Eseguito: <code>${trade_pnl:+.2f}</code>\n"
                        f"• PnL Giornaliero: <code>${state['daily_pnl'] + trade_pnl:+.2f}</code>"
                    )
                    send_telegram_message(msg_close)
                    
                    state["daily_pnl"] += trade_pnl
                    state["active_tickets"].remove(t)
                    save_state(state)
            
            # Riconcilia nuove posizioni rilevate all'istante
            for pos in (positions or []):
                if pos.ticket not in state["active_tickets"]:
                    state["active_tickets"].append(pos.ticket)
                    save_state(state)
            
            # 6. Logica Confluente di Ingresso (se non ci sono posizioni attive e lo spread è sotto limite)
            if not positions:
                sym_info = mt5.symbol_info(SYMBOL)
                if sym_info is None:
                    time.sleep(10)
                    continue
                
                # Classificazione del regime tramite Entropia di Lempel-Ziv
                regime = "TREND" if entropy < 0.65 else "MEAN_REVERSION"
                
                # Calcolo distanze delle barriere orizzontali in punti
                sl_dist = round(SL_ATR_MULT * atr, 2)
                tp_dist = round(TP_ATR_MULT * atr, 2)
                
                # Definizione segnali e sizing in base al regime
                if regime == "TREND":
                    setup_buy = (price > upper_channel and trend_score > 0.3)
                    setup_sell = (price < lower_channel and trend_score < -0.3)
                    comment_suffix = f"TREND T:{trend_score:.2f}"
                    risk_fraction = 0.005 + 0.010 * abs(trend_score)
                else:
                    setup_buy = (z_score < -Z_THRESHOLD and trend_score >= -0.2)
                    setup_sell = (z_score > Z_THRESHOLD and trend_score <= 0.2)
                    comment_suffix = f"MR Z:{z_score:.2f}"
                    risk_fraction = 0.005 + 0.010 * min(1.0, abs(z_score) / 3.0)
                
                # Controllo microstrutturale dello spread (López de Prado, Cap. 19)
                if spread > spread_limit:
                    setup_buy = False
                    setup_sell = False
                    # Non eseguiamo ma continuiamo il monitoraggio
                
                if setup_buy or setup_sell:
                    # Calcolo Position Size ATR-Based con rischio dinamico
                    acct_info = mt5.account_info()
                    acct_balance = acct_info.balance if acct_info is not None else INITIAL_BALANCE
                    risk_usd = acct_balance * risk_fraction
                    risk_usd = max(50.0, min(150.0, risk_usd))  # Limiti di sicurezza (0.5% - 1.5%)
                    
                    tick_size = sym_info.trade_tick_size if sym_info.trade_tick_size > 0 else 0.01
                    tick_value = sym_info.trade_tick_value if sym_info.trade_tick_value > 0 else 1.0
                    contract_size = getattr(sym_info, 'trade_contract_size', 1.0) or 1.0
                    
                    if sym_info.trade_calc_mode == 4:
                        real_tick_value = tick_value * contract_size
                    else:
                        real_tick_value = tick_value
                        
                    risk_per_lot = (sl_dist / tick_size) * real_tick_value
                    volume_lotti = risk_usd / risk_per_lot
                    volume_lotti = max(sym_info.volume_min, min(sym_info.volume_max, volume_lotti))
                    volume_lotti = round(volume_lotti, 2)
                    
                    if setup_buy:
                        sl = tick.ask - sl_dist
                        tp = tick.ask + tp_dist
                        
                        req = {
                            "action": mt5.TRADE_ACTION_DEAL,
                            "symbol": SYMBOL,
                            "volume": volume_lotti,
                            "type": mt5.ORDER_TYPE_BUY,
                            "price": tick.ask,
                            "sl": round(sl, 2),
                            "tp": round(tp, 2),
                            "deviation": 20,
                            "magic": MAGIC_NUMBER,
                            "comment": f"AFML B {comment_suffix}",
                            "type_time": mt5.ORDER_TIME_GTC,
                            "type_filling": mt5.ORDER_FILLING_IOC
                        }
                        res = mt5.order_send(req)
                        if res.retcode == mt5.TRADE_RETCODE_DONE:
                            state["active_tickets"].append(res.order)
                            state["daily_trades_count"] += 1
                            save_state(state)
                            
                            msg_trade = (
                                f"🟢 <b>AFML BUY Aperto! ({regime})</b>\n"
                                f"• Asset: <code>{SYMBOL}</code>\n"
                                f"• Lotti: <code>{volume_lotti:.2f}</code> (Rischio: ${risk_usd:.1f})\n"
                                f"• Prezzo: <code>${tick.ask:.2f}</code>\n"
                                f"• SL / TP: <code>${sl:.2f} / ${tp:.2f}</code>\n"
                                f"• Z-Score MAD: <code>{z_score:.2f}</code>\n"
                                f"• Trend Score: <code>{trend_score:.2f}</code>\n"
                                f"• LZ Entropy: <code>{entropy:.2f}</code>"
                            )
                            send_telegram_message(msg_trade)
                            
                    elif setup_sell:
                        sl = tick.bid + sl_dist
                        tp = tick.bid - tp_dist
                        
                        req = {
                            "action": mt5.TRADE_ACTION_DEAL,
                            "symbol": SYMBOL,
                            "volume": volume_lotti,
                            "type": mt5.ORDER_TYPE_SELL,
                            "price": tick.bid,
                            "sl": round(sl, 2),
                            "tp": round(tp, 2),
                            "deviation": 20,
                            "magic": MAGIC_NUMBER,
                            "comment": f"AFML S {comment_suffix}",
                            "type_time": mt5.ORDER_TIME_GTC,
                            "type_filling": mt5.ORDER_FILLING_IOC
                        }
                        res = mt5.order_send(req)
                        if res.retcode == mt5.TRADE_RETCODE_DONE:
                            state["active_tickets"].append(res.order)
                            state["daily_trades_count"] += 1
                            save_state(state)
                            
                            msg_trade = (
                                f"🔴 <b>AFML SELL Aperto! ({regime})</b>\n"
                                f"• Asset: <code>{SYMBOL}</code>\n"
                                f"• Lotti: <code>{volume_lotti:.2f}</code> (Rischio: ${risk_usd:.1f})\n"
                                f"• Prezzo: <code>${tick.bid:.2f}</code>\n"
                                f"• SL / TP: <code>${sl:.2f} / ${tp:.2f}</code>\n"
                                f"• Z-Score MAD: <code>{z_score:.2f}</code>\n"
                                f"• Trend Score: <code>{trend_score:.2f}</code>\n"
                                f"• LZ Entropy: <code>{entropy:.2f}</code>"
                            )
                            send_telegram_message(msg_trade)
                            
            # Stampa progresso sulla console con indicazioni sul regime e spread
            regime_char = "📈" if entropy < 0.65 else "🔄"
            spread_status = "⚠️" if spread > spread_limit else "✅"
            print(f"\r[{datetime.now().strftime('%H:%M:%S')}] P:{price:.2f} | Z:{z_score:+.2f} | T:{trend_score:+.2f} | H:{entropy:.2f}({regime_char}) | Sp:{spread:.2f}{spread_status}(Lim:{spread_limit:.2f}) | Pos:{len(positions)} | PnL Oggi:${state['daily_pnl']:+.2f}", end="", flush=True)
            time.sleep(10)
            
    except KeyboardInterrupt:
        print("\n[INFO] Arresto del bot richiesto dall'utente.")
    finally:
        mt5.shutdown()

if __name__ == "__main__":
    run_prop_trader()
