# CGU 動態理財機器人期末專題 (Dynamic Robo-Advisor)

本專案整合四份課程作業並補齊期末專題所有要求：

- **作業 1 (`profiler.py`)**：長庚大學數位金融科技三維度動態風險畫像（傳統風險 + 客觀財務 + 行為情緒 NLP 關鍵字分析 + 4 測試範本 + JSON 輸出），並動態映射至 Black-Litterman 風險趨避係數 δ 與行為金融護欄約束。
- **作業 2 (`engine.py`)**：跨資產 ETF 池 (`SPY`, `QQQ`, `TLT`, `GLD`, `VNQ`) 的風險報酬、相關係數矩陣與年化共變異數矩陣分析。
- **作業 3 (`data/prices_cache.csv` + `engine.py`)**：本地價格快取凍結機制與固定隨機種子 (`seed=42`) 效率前緣模擬。
- **作業 4 修正版 (`engine.py`)**：修復原作業 4 兩大關鍵問題：
  1. 修正 `yfinance` 多標的欄位按字母排序造成共變異數標籤與 `P/Q` 錯位（明確依 `config['tickers']` 重排）。
  2. 移除即時 `yf.Ticker().info['marketCap']`，改採 `config.json` 固定基準權重 `w_mkt_fixed` 消除前視偏誤並確保 100% 可重現。
- **期末三大硬性要求**：
  1. **回測 (Backtesting)**：事件驅動滾動窗口再平衡回測（含手續費、零股/整股選項、現金追蹤、4 策略淨值與 MDD 比較）。
  2. **可重現性 (Reproducibility)**：`config.json` + 凍結快取 `data/prices_cache.csv` + SHA-256 指紋 (`config_hash` / `data_hash` / `trades_hash` / `result_hash`) + 網頁一鍵驗證。
  3. **交易紀錄 (Trading Records)**：完整買賣明細 (`trades.csv`)，含 `trade_id`、`date`、`ticker`、`action`、`price`、`shares`、`gross_amount`、`fee`、`cash_after`、`reason`。

---

## 快速步驟：如何在 5 分鐘內取得可繳交的公開網址

### 步驟 1：在本機下載並凍結真實市場資料 (強烈建議先做！)
開啟終端機進入本資料夾，安裝套件並執行一次真實資料快取與驗證：

```bash
pip install -r requirements.txt
python engine.py --refresh-data --verify-repro
```

這會自動從 **Yahoo Finance** 抓回 `SPY / QQQ / TLT / GLD / VNQ` 調整後收盤價，存成 `data/prices_cache.csv` 與 `data/data_manifest.json`，同時在 `outputs/` 產生完整 `trades.csv`、`equity_curve.csv`、`performance_summary.csv` 與 `reproducibility_manifest.json`，並驗證兩次重跑 SHA-256 完全一致。

### 步驟 2：先在本機預覽網頁 (可選)
```bash
streamlit run app.py
```

### 步驟 3：上傳到 GitHub (設定為 Public)
在 GitHub 建立一個 **Public** Repository，把整個資料夾內容（包含剛產生的 **`data/prices_cache.csv`** 與 **`data/data_manifest.json`**）全部 Push 上去。這樣雲端伺服器啟動時會直接讀取你凍結好的真實市場快照，**秒開、不怕 Yahoo Finance 限流、且每次重跑結果 100% 一致**。

### 步驟 4：部署取得公開繳交網址 (二選一)

#### 方案 A：Render (與同學 `*.onrender.com` 相同平台，已附 `render.yaml`)
1. 前往 [render.com](https://render.com) 使用 GitHub 帳號登入。
2. 點選 **New + → Blueprint**，選擇你剛建立的 GitHub Repository（系統會自動偵測 `render.yaml`）。
3. 點擊 **Apply**，等待約 2–4 分鐘建置完成，即可獲得 `https://<your-service-name>.onrender.com` 網址！
   - 若手動選擇 **Web Service**：
     - Runtime: `Python 3`
     - Build Command: `pip install -r requirements.txt`
     - Start Command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
     - Instance Type: `Free`

#### 方案 B：Streamlit Community Cloud (最快免設定，網址為 `*.streamlit.app`)
1. 前往 [share.streamlit.io](https://share.streamlit.io) 使用 GitHub 登入。
2. 點選 **Create app → Yup, I have an app**，選擇 Repo、Branch (`main`)、Main file path (`app.py`)。
3. 點選 **Deploy!**，確保 Sharing 權限為 **Public**。

---

## 繳交前自檢清單 (教授與助教視角)

- [ ] 用瀏覽器**無痕視窗**（未登入任何帳號）開啟 Demo 網址，確認能直接顯示頁面、無需登入。
- [ ] **Render / Streamlit 免費方案若閒置會休眠**：繳交前與簡報前先自己打開一次喚醒服務（初次喚醒約 30–60 秒）。
- [ ] 確認 5 個分頁皆可正常切換、切換左側「投資人範本」後權重與回測結果會連動更新。
- [ ] 到 **Tab 5** 按下「🧪 一鍵驗證可重現性」，確認顯示綠色 `result_hash` 完全一致，並測試下載 `trades.csv`。
- [ ] 檢查 GitHub Repo 為 **Public**，並保留 `data/prices_cache.csv`、`config.json` 與 `requirements.txt` 供助教本機重現。
