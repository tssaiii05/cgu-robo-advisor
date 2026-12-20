"""
動態投資人風險畫像系統 (整合自 作業1.html)
- 傳統風險評估 (Baseline)
- 客觀財務條件 (Financial Capacity)
- 行為與情緒語意分析 (Behavioral & Emotional NLP)
- 動態對應至 Black-Litterman 風險趨避係數 (delta) 與行為金融護欄約束
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Any, List


DEMO_PERSONAS: Dict[str, Dict[str, Any]] = {
    "fomo_aggressive": {
        "label": "積極型 FOMO 追高族 (高風險偏好 + 高從眾/過度自信)",
        "age_group": 20,
        "experience": 2,
        "financial_goal": "aggressive",
        "loss_capacity": 35,
        "risk_tolerance": 5,
        "monthly_cash_flow": 2,
        "investable_assets": 1,
        "time_horizon": 2,
        "liquidity_need": 2,
        "debt_ratio": 30,
        "q_market_drop": "如果跌 20% 我會覺得很緊張但又想趁低點開槓桿抄底一次賺回來，不然虧損太難受了，我一定能抓到反彈轉折點。",
        "q_volatility_feeling": "最近波動超大，我每天一直盯盤看籌碼，看到帳面綠字會焦慮睡不好，但又覺得自己選股眼光很準一定能打敗大盤。",
        "q_peer_fomo": "朋友靠 AI 股票賺 30% 我只有 5% 真的超焦慮！我會馬上賣掉手中漲很慢的標的，重押追進大家都在討論的 AI 熱門股，絕對不能錯過這波行情！",
    },
    "balanced_planner": {
        "label": "穩健型長期規劃者 (高財務能力 + 情緒穩定紀律佳)",
        "age_group": 35,
        "experience": 3,
        "financial_goal": "growth",
        "loss_capacity": 20,
        "risk_tolerance": 3,
        "monthly_cash_flow": 4,
        "investable_assets": 3,
        "time_horizon": 4,
        "liquidity_need": 1,
        "debt_ratio": 10,
        "q_market_drop": "我會先檢視持股基本面與總經環境。如果是系統性市場回檔，我會按照原本的資產配置紀律分批逢低加碼，因為長期趨勢依然向上，不需要恐慌殺低。",
        "q_volatility_feeling": "雖然每天新聞都在報大漲大跌，但因為我有預留一年緊急預備金，且採取全球分散配置，目前心情非常平穩，不會每天盯盤影響工作。",
        "q_peer_fomo": "替朋友開心，但不會因此盲目追高單一熱門題材。每個人的風險承受度不同，我會維持自己的核心策略，嚴守再平衡紀律。",
    },
    "anxious_conservative": {
        "label": "保守型高焦慮存股族 (高損失規避 + 市場波動焦慮)",
        "age_group": 50,
        "experience": 1,
        "financial_goal": "preservation",
        "loss_capacity": 5,
        "risk_tolerance": 1,
        "monthly_cash_flow": 2,
        "investable_assets": 3,
        "time_horizon": 2,
        "liquidity_need": 3,
        "debt_ratio": 0,
        "q_market_drop": "一個月跌 20% 我完全無法接受！這都是辛苦存下來的退休老本，我會非常恐慌害怕繼續跌，應該會立刻全部停損賣出換回定存保本。",
        "q_volatility_feeling": "最近市場震盪讓我壓力很大、很擔心本金受損，每天看到新聞下跌就覺得不安，寧願少賺也不想承受虧損的痛苦。",
        "q_peer_fomo": "雖然羨慕朋友賺 30%，但科技股波動太可怕了，我不敢跟風買進，還是覺得把錢放在高股息或定存比較安心。",
    },
    "capacity_mismatch": {
        "label": "風險錯配型年輕族 (想衝高報酬但流動性與負債吃緊)",
        "age_group": 20,
        "experience": 2,
        "financial_goal": "aggressive",
        "loss_capacity": 30,
        "risk_tolerance": 5,
        "monthly_cash_flow": 1,
        "investable_assets": 1,
        "time_horizon": 1,
        "liquidity_need": 4,
        "debt_ratio": 60,
        "q_market_drop": "我年底就要用到這筆錢付頭期款與還貸款，如果跌 20% 我雖然想拼反彈，但資金壓力很大可能會被迫砍在低點。",
        "q_volatility_feeling": "因為背負較高負債且短期內需要動用資金，市場波動讓我既想靠短線衝刺賺快錢，又擔心本金縮水。",
        "q_peer_fomo": "看到別人賺 30% 會很想跟單快速累積本金，考慮把預備要用的資金也投入熱門題材搏一把。",
    },
}


LEXICONS: Dict[str, List[str]] = {
    "anxiety": [
        "焦慮", "緊張", "恐慌", "害怕", "擔心", "睡不好", "壓力", "不安", "崩潰", "可怕",
        "盯盤", "心驚", "受不了", "無法接受", "panic", "anxious", "worried", "stress", "scared"
    ],
    "loss_aversion": [
        "停損", "賣出", "賣掉", "保本", "虧損", "賠錢", "老本", "定存", "少賺", "砍在",
        "痛苦", "縮水", "出場", "不敢", "cut loss", "sell", "protect", "lose", "loss"
    ],
    "confidence": [
        "紀律", "基本面", "長期", "分批", "加碼", "定期定額", "配置", "平穩", "冷靜", "理性",
        "分散", "再平衡", "平常心", "安心", "研究", "原則", "discipline", "long-term", "calm", "rational", "fundamentals"
    ],
    "herding": [
        "跟風", "追高", "追進", "熱門", "大家都在", "朋友", "羨慕", "錯過", "fomo", "跟單",
        "別人", "重押", "主流", "題材", "ai 股", "herd", "follow", "crowd", "miss out"
    ],
    "overconfidence": [
        "一定能", "打敗大盤", "眼光很準", "抄底", "轉折點", "槓桿", "短線", "賺快錢", "搏一把",
        "all in", "重押", "精準", "預測", "beat the market", "leverage", "sure", "easy"
    ],
}


def _clamp(num: float, low: int = 10, high: int = 96) -> int:
    return int(max(low, min(high, round(num))))


def analyze_behavioral_nlp(q1: str, q2: str, q3: str, risk_tolerance: int) -> Dict[str, Any]:
    combined = f"{q1} {q2} {q3}".lower()

    counts: Dict[str, int] = {}
    detected_keywords: List[Dict[str, str]] = []
    for trait, words in LEXICONS.items():
        hit_count = 0
        for w in words:
            if w in combined:
                hit_count += 1
                detected_keywords.append({"trait": trait, "keyword": w})
        counts[trait] = hit_count

    anxiety = _clamp(22 + counts["anxiety"] * 15 - counts["confidence"] * 4)
    loss_aversion = _clamp(25 + counts["loss_aversion"] * 14 + (6 - risk_tolerance) * 4 - counts["confidence"] * 3)
    confidence = _clamp(38 + counts["confidence"] * 13 - counts["anxiety"] * 6)
    herding = _clamp(18 + counts["herding"] * 16 - counts["confidence"] * 3)
    overconfidence = _clamp(16 + counts["overconfidence"] * 17 + (10 if risk_tolerance >= 4 else 0) - counts["loss_aversion"] * 4)

    stability_raw = (
        (100 - anxiety) * 0.28
        + (100 - herding) * 0.24
        + (100 - overconfidence) * 0.20
        + confidence * 0.28
    )
    behavioral_stability_score = _clamp(stability_raw, 15, 98)

    return {
        "indicators": {
            "anxiety": anxiety,
            "loss_aversion": loss_aversion,
            "confidence": confidence,
            "herding": herding,
            "overconfidence": overconfidence,
        },
        "behavioral_stability_score": behavioral_stability_score,
        "detected_keywords": detected_keywords,
    }


def generate_investor_profile(inputs: Dict[str, Any], include_timestamp: bool = True) -> Dict[str, Any]:
    age = int(inputs["age_group"])
    experience = int(inputs["experience"])
    financial_goal = str(inputs["financial_goal"])
    loss_capacity = int(inputs["loss_capacity"])
    risk_tolerance = int(inputs["risk_tolerance"])

    monthly_cash_flow = int(inputs["monthly_cash_flow"])
    investable_assets = int(inputs["investable_assets"])
    time_horizon = int(inputs["time_horizon"])
    liquidity_need = int(inputs["liquidity_need"])
    debt_ratio = int(inputs["debt_ratio"])

    q1 = str(inputs["q_market_drop"]).strip()
    q2 = str(inputs["q_volatility_feeling"]).strip()
    q3 = str(inputs["q_peer_fomo"]).strip()

    # Pillar 1: Traditional Baseline Risk Score
    age_score_map = {20: 90, 35: 75, 50: 50, 65: 25}
    goal_score_map = {"preservation": 20, "income": 45, "growth": 75, "aggressive": 95}
    exp_score = experience * 25
    loss_cap_score = ((loss_capacity - 5) / 35.0) * 100.0
    risk_tol_score = ((risk_tolerance - 1) / 4.0) * 100.0

    baseline_risk_score = int(round(
        age_score_map.get(age, 60) * 0.15
        + exp_score * 0.15
        + goal_score_map.get(financial_goal, 50) * 0.25
        + loss_cap_score * 0.20
        + risk_tol_score * 0.25
    ))

    # Pillar 2: Objective Financial Capacity Score
    cash_flow_score = monthly_cash_flow * 25
    assets_score = investable_assets * 25
    horizon_score = time_horizon * 25
    liquidity_score = (5 - liquidity_need) * 25
    debt_score = max(0.0, 100.0 - (debt_ratio / 70.0) * 100.0)

    financial_capacity_score = int(round(
        cash_flow_score * 0.22
        + assets_score * 0.20
        + horizon_score * 0.23
        + liquidity_score * 0.20
        + debt_score * 0.15
    ))

    # Pillar 3: Behavioral & Emotional NLP
    nlp = analyze_behavioral_nlp(q1, q2, q3, risk_tolerance)
    ind = nlp["indicators"]
    behavioral_stability_score = nlp["behavioral_stability_score"]

    # Composite Dynamic Risk Score
    composite_score = int(round(
        baseline_risk_score * 0.40
        + financial_capacity_score * 0.40
        + behavioral_stability_score * 0.20
    ))
    capacity_gap = baseline_risk_score - financial_capacity_score
    if financial_capacity_score < 40 and composite_score > 52:
        composite_score = int(round((composite_score + financial_capacity_score) / 2.0))

    # Investor Archetype
    if composite_score < 38:
        archetype = {
            "code": "CONSERVATIVE_DEFENDER",
            "zh_name": "保守防禦型",
            "en_name": "Conservative Defender",
            "risk_level": "RR2 · 保守防禦級",
            "description": "首要目標為確保本金安全與高流動性，對短期回檔敏感度較高，適合以公債與黃金防禦資產為核心。",
            "base_delta": 6.0,
            "base_equity_cap": 0.45,
            "base_defensive_floor": 0.45,
            "base_single_cap": 0.40,
        }
    elif composite_score < 58:
        archetype = {
            "code": "MODERATE_STRATEGIST",
            "zh_name": "穩健平衡型",
            "en_name": "Moderate Strategist",
            "risk_level": "RR3 · 穩健平衡級",
            "description": "追求風險與報酬的長期均衡，透過跨資產股債與黃金分散配置控制下檔波動。",
            "base_delta": 3.5,
            "base_equity_cap": 0.65,
            "base_defensive_floor": 0.25,
            "base_single_cap": 0.45,
        }
    elif composite_score < 76:
        archetype = {
            "code": "GROWTH_SEEKER",
            "zh_name": "成長進取型",
            "en_name": "Growth Seeker",
            "risk_level": "RR4 · 成長進取級",
            "description": "具備良好的財務承擔能力與中長期視野，願意承受市場常態波動以追求長期資本增值。",
            "base_delta": 2.0,
            "base_equity_cap": 0.85,
            "base_defensive_floor": 0.10,
            "base_single_cap": 0.55,
        }
    else:
        archetype = {
            "code": "AGGRESSIVE_OPPORTUNIST",
            "zh_name": "積極衝刺型",
            "en_name": "Aggressive Opportunist",
            "risk_level": "RR5 · 積極衝刺級",
            "description": "風險承受意願極高，鎖定成長型核心資產追求超額報酬，仍需留意情緒紀律與回檔控管。",
            "base_delta": 1.2,
            "base_equity_cap": 0.95,
            "base_defensive_floor": 0.05,
            "base_single_cap": 0.65,
        }

    # Behavioral Modifier & Emotional State
    if ind["herding"] >= 65 and ind["overconfidence"] >= 60:
        modifier = "具 FOMO 從眾與過度自信傾向 · Herding & Overconfident"
    elif ind["herding"] >= 65:
        modifier = "具從眾追高傾向 · Herding-Prone"
    elif ind["anxiety"] >= 65 or ind["loss_aversion"] >= 68:
        modifier = "高損失規避與波動敏感 · Loss-Averse & Sensitive"
    elif ind["overconfidence"] >= 68:
        modifier = "高主動自信傾向 · High Conviction / Overconfident"
    else:
        modifier = "紀律穩健型 · Emotionally Disciplined"

    if ind["anxiety"] >= 65:
        emotional_state = "波動焦慮 High Market Anxiety"
    elif ind["herding"] >= 65:
        emotional_state = "追高亢奮 FOMO / Herding Impulse"
    elif ind["confidence"] >= 70:
        emotional_state = "沉著紀律 Disciplined & Confident"
    else:
        emotional_state = "理性冷靜 Calm & Rational"

    # Translate Profile & Behavioral Bias into Black-Litterman Quantitative Guardrails
    delta = archetype["base_delta"]
    equity_cap = archetype["base_equity_cap"]
    defensive_floor = archetype["base_defensive_floor"]
    single_cap = archetype["base_single_cap"]
    qqq_cap = single_cap
    guardrail_notes: List[str] = []

    alerts: List[Dict[str, str]] = []
    if capacity_gap >= 18:
        delta += 1.0
        equity_cap = max(0.35, round(equity_cap - 0.15, 2))
        guardrail_notes.append("風險偏好 > 財務能力 (差距≥18)：δ 上調 +1.0，股票類上限下調 15%")
        alerts.append({
            "level": "warning",
            "title": "風險偏好與財務承擔能力錯配 (Capacity Mismatch)",
            "text": f"主觀風險偏好 ({baseline_risk_score}分) 顯著高於客觀財務條件 ({financial_capacity_score}分)，已啟動審慎護欄降低股票配置上限。"
        })

    if ind["herding"] >= 60:
        qqq_cap = min(qqq_cap, 0.25)
        guardrail_notes.append("從眾 / FOMO 偏誤 (≥60)：單一科技股 ETF (QQQ) 上限鎖定 25%")
        alerts.append({
            "level": "danger",
            "title": "偵測到高度從眾傾向 (FOMO / Herding Alert)",
            "text": f"NLP 指標顯示從眾分數偏高 ({ind['herding']}/100)，量化模型已將高波動科技股 QQQ 上限鎖定於 25%。"
        })

    if ind["anxiety"] >= 60 or ind["loss_aversion"] >= 65:
        delta += 1.0
        defensive_floor = min(0.60, round(defensive_floor + 0.10, 2))
        guardrail_notes.append("波動焦慮 (≥60) 或損失規避 (≥65)：δ 上調 +1.0，防禦資產 (TLT+GLD) 下限 +10%")
        alerts.append({
            "level": "warning",
            "title": "高損失規避與波動焦慮提醒 (Loss Aversion & Anxiety)",
            "text": f"焦慮 ({ind['anxiety']}/100) / 損失規避 ({ind['loss_aversion']}/100) 偏高，模型自動提高防禦型公債與黃金配置下限。"
        })

    if ind["overconfidence"] >= 65:
        single_cap = min(single_cap, 0.35)
        qqq_cap = min(qqq_cap, single_cap)
        guardrail_notes.append("過度自信 (≥65)：任一單一資產權重上限鎖定 35%")
        alerts.append({
            "level": "info",
            "title": "過度自信與集中度風險提醒 (Overconfidence Check)",
            "text": f"過度自信指標 ({ind['overconfidence']}/100) 偏高，已啟動分散化約束，單一標的上限不超過 35%。"
        })

    if not alerts:
        guardrail_notes.append("未觸發額外行為偏誤懲罰，採用標準原型參數與定期再平衡。")
        alerts.append({
            "level": "success",
            "title": "行為紀律與財務結構高度一致 (Optimal Alignment)",
            "text": "主觀風險偏好、客觀財務能力與情緒穩定度均衡，依動態原型風險趨避係數執行最佳化。"
        })

    strategy_params = {
        "delta": round(delta, 2),
        "equity_cap": round(equity_cap, 2),
        "defensive_floor": round(defensive_floor, 2),
        "single_cap": round(single_cap, 2),
        "qqq_cap": round(qqq_cap, 2),
        "guardrail_notes": guardrail_notes,
    }

    discipline_score = max(15, 100 - int(round((ind["herding"] + ind["overconfidence"]) / 2.0)))

    payload = {
        "schema_version": "CGU-DFT-InvestorProfile-v3.0",
        "generated_at": datetime.now(timezone.utc).isoformat() if include_timestamp else "DETERMINISTIC",
        "pillar_1_traditional_risk": {
            "age_group": age,
            "experience_level": experience,
            "primary_goal": financial_goal,
            "max_loss_tolerance_pct": loss_capacity,
            "subjective_risk_tolerance_1_to_5": risk_tolerance,
            "baseline_risk_score": baseline_risk_score,
        },
        "pillar_2_financial_capacity": {
            "monthly_cash_flow_tier": monthly_cash_flow,
            "investable_assets_tier": investable_assets,
            "time_horizon_tier": time_horizon,
            "liquidity_need_1_to_4": liquidity_need,
            "debt_to_income_pct": debt_ratio,
            "financial_capacity_score": financial_capacity_score,
        },
        "pillar_3_behavioral_nlp": {
            "raw_responses": {
                "scenario_market_drop_20pct": q1,
                "scenario_volatility_feeling": q2,
                "scenario_peer_fomo_30pct": q3,
            },
            "behavioral_indicators_0_to_100": ind,
            "detected_nlp_features": nlp["detected_keywords"],
            "behavioral_stability_score": behavioral_stability_score,
        },
        "dynamic_profile_synthesis": {
            "composite_risk_score": composite_score,
            "investor_type_code": archetype["code"],
            "investor_type_label": f"{archetype['zh_name']} ({archetype['en_name']})",
            "risk_rating": archetype["risk_level"],
            "behavioral_modifier": modifier,
            "emotional_state": emotional_state,
            "capacity_appetite_gap": capacity_gap,
            "strategy_params": strategy_params,
        },
    }

    return {
        "baseline_risk_score": baseline_risk_score,
        "financial_capacity_score": financial_capacity_score,
        "behavioral_stability_score": behavioral_stability_score,
        "composite_score": composite_score,
        "capacity_gap": capacity_gap,
        "horizon_score": horizon_score,
        "risk_tol_score": int(round(risk_tol_score)),
        "discipline_score": discipline_score,
        "indicators": ind,
        "detected_keywords": nlp["detected_keywords"],
        "archetype": archetype,
        "modifier": modifier,
        "emotional_state": emotional_state,
        "alerts": alerts,
        "strategy_params": strategy_params,
        "payload": payload,
    }
