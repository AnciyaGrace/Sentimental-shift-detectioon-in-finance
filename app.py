import streamlit as st
import asyncio
import requests
import xml.etree.ElementTree as ET
from playwright.async_api import async_playwright
from transformers import pipeline
import pandas as pd
import plotly.express as px
from datetime import datetime
import os
import time

# --- 1. CONFIGURATION ---
DB_FILE = "sentiment_history.csv"
TICKERS = ["AAPL", "TSLA", "GOOGL", "AMZN", "MSFT"]

@st.cache_resource
def load_finbert():
    return pipeline("sentiment-analysis", model="ProsusAI/finbert")

finbert = load_finbert()

if not os.path.exists(DB_FILE):
    pd.DataFrame(columns=["Timestamp", "Ticker", "Sentiment"]).to_csv(DB_FILE, index=False)

# --- 2. DATA ACQUISITION ---
async def fetch_news_playwright(ticker):
    """Scan using Playwright with better anti-detection."""
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
            page = await context.new_page()
            # Direct news search is more reliable
            url = f"https://www.google.com/search?q={ticker}+stock+news&tbm=nws"
            await page.goto(url, wait_until="domcontentloaded", timeout=15000)
            await page.wait_for_timeout(1000) 
            headlines = await page.locator('div[role="heading"]').all_inner_texts()
            await browser.close()
            valid = [h.strip() for h in headlines if len(h) > 20]
            if valid: return valid[:5]
    except:
        pass
    
    # FALLBACK: RSS (If Playwright fails, this usually works)
    try:
        rss_url = f"https://news.google.com/rss/search?q={ticker}+stock+when:1d"
        res = requests.get(rss_url, timeout=5)
        root = ET.fromstring(res.content)
        return [item.find('title').text for item in root.findall('./channel/item')[:5]]
    except:
        return []

def analyze_sentiment(headlines):
    if not headlines: return None
    results = finbert(headlines)
    processed = []
    for i, res in enumerate(results):
        score = res['score'] if res['label'] == 'positive' else (-res['score'] if res['label'] == 'negative' else 0)
        processed.append({"Headline": headlines[i], "Sentiment": res['label'].upper(), "Score": round(score, 4)})
    return pd.DataFrame(processed)

# --- 3. UI LAYOUT ---
st.set_page_config(page_title="Big 5 Sentiment Shift", layout="wide", page_icon="📈")
st.title("🛰️ Big Five Sentiment Shift Detector")
st.caption(f"Real-time Analysis Engine | Monitoring Active")

cols = st.columns(len(TICKERS))
scan_triggered = st.button('🚀 TRIGGER REAL-TIME SCAN')

if scan_triggered:
    new_scan_results = []
    for i, ticker in enumerate(TICKERS):
        with cols[i]:
            with st.spinner(f"📡 {ticker}..."):
                # Run the async scraper safely
                news = asyncio.run(fetch_news_playwright(ticker))
                
                if news:
                    df = analyze_sentiment(news)
                    avg_score = df["Score"].mean()
                    new_scan_results.append({
                        "Timestamp": datetime.now(), # Save as object, not string
                        "Ticker": ticker,
                        "Sentiment": avg_score
                    })

                    status_label = "STABLE"
                    delta_color = "off"
                    if avg_score > 0.10: status_label, delta_color = "BULLISH SHIFT", "normal"
                    elif avg_score < -0.10: status_label, delta_color = "BEARISH SHIFT", "inverse"

                    st.metric(label=ticker, value=f"{avg_score:.2f}", delta=status_label, delta_color=delta_color)
                    with st.expander("Scraped News Details"):
                        st.dataframe(df, hide_index=True)
                else:
                    st.error(f"Scan Failed: {ticker}")

    if new_scan_results:
        history_df = pd.read_csv(DB_FILE)
        history_df = pd.concat([history_df, pd.DataFrame(new_scan_results)], ignore_index=True)
        history_df.to_csv(DB_FILE, index=False)
        st.rerun()

# --- 4. LINE GRAPH ---
st.divider()
st.subheader("📈 Sentiment Deviation over Time (Z-Score)")

if os.path.exists(DB_FILE):
    history_df = pd.read_csv(DB_FILE)
    if not history_df.empty:
        # FIX: The 'mixed' format prevents the parsing error from your screenshot
        history_df['Timestamp'] = pd.to_datetime(history_df['Timestamp'], format='mixed')
        
        z_plot_data = []
        for ticker in TICKERS:
            t_history = history_df[history_df['Ticker'] == ticker].sort_values(by='Timestamp')
            
            if len(t_history) >= 2:
                for idx in range(len(t_history)):
                    subset = t_history.iloc[:idx+1]
                    mu = subset['Sentiment'].mean()
                    sigma = subset['Sentiment'].std()
                    curr_val = subset['Sentiment'].iloc[-1]
                    # Math safety check
                    z = (curr_val - mu) / sigma if (sigma and sigma > 0.001) else 0
                    z_plot_data.append({"Time": t_history['Timestamp'].iloc[idx], "Ticker": ticker, "Z-Score": z})
        
        if z_plot_data:
            z_line_df = pd.DataFrame(z_plot_data)
            fig = px.line(z_line_df, x='Time', y='Z-Score', color='Ticker',
                          template="plotly_dark", markers=True)
            fig.add_hline(y=1.96, line_dash="dash", line_color="green", annotation_text="Bullish Shift")
            fig.add_hline(y=-1.96, line_dash="dash", line_color="red", annotation_text="Bearish Shift")
            fig.update_yaxes(range=[-4, 4])
            st.plotly_chart(fig, use_container_width=True)

# Final History Log
with st.expander("Show History Log", expanded=False):
    st.dataframe(history_df.sort_values(by="Timestamp", ascending=False), 
                 use_container_width=True, hide_index=True)