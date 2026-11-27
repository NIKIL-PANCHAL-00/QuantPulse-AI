import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

REGIME_MAP = {
    0: "Low-Vol / Bull",
    1: "Medium-Vol / Sideways",
    2: "High-Vol / Crash",
}


def _build_fallback_report(context: dict) -> str:
    return (
        f"# QuantPulse AI — Risk Report ({context['latest_date']})\n\n"
        f"- **Close Price:** {context['latest_close']}\n"
        f"- **Detected Regime:** {context['market_regime']}\n"
        f"- **Anomaly Flag:** {'YES (Alert)' if context['is_anomaly'] else 'Normal'}\n"
        f"- **Next-Day Up Probability (XGBoost):** {context['prob_up_next_day']}%\n"
        f"- **30-Day 95% VaR / CVaR:** {context['var_95_pct']}% / {context['cvar_95_pct']}%\n\n"
        "## Top SHAP Drivers\n"
        + "\n".join(
            f"- **{d['feature']}** (val={d['value']}): SHAP={d['shap_impact']} ({d['direction']})"
            for d in context["top_shap_drivers"]
        )
    )


def generate_risk_report(
    context: dict,
    model_id: str = "gemini-3.8-flash",
    save_path: str = "outputs/reports/executive_risk_report.md",
) -> str:
    """
    Uses Google GenAI SDK to synthesize quantitative metrics, HMM regime,
    Monte Carlo VaR, and SHAP drivers into an executive risk memo.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    system_prompt = (
        "You are a Senior Quantitative Risk Analyst at a hedge fund. "
        "Write a concise, institutional-grade Executive Market Risk Report in Markdown. "
        "Structure it into: 1) Market Regime & Volatility Assessment, "
        "2) Model Signal & SHAP Explainability Drivers, "
        "3) Tail Risk (Monte Carlo VaR/CVaR), and 4) Actionable Risk Stance. "
        "Use exact numbers from the provided JSON. Do not invent data."
    )

    user_prompt = (
        "Generate today's Executive Risk Report based on this quantitative telemetry:\n\n"
        f"```json\n{json.dumps(context, indent=2)}\n```"
    )

    if not api_key or api_key == "your_api_key_here":
        print("[WARN] GEMINI_API_KEY not set in .env. Generating local structured fallback report.")
        report_text = _build_fallback_report(context)
    else:
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=model_id,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                ),
            )
            report_text = response.text
        except Exception as e:
            print(f"[WARN] Gemini API failed ({e}). Generating local structured fallback report.")
            report_text = _build_fallback_report(context)

    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"[INFO] Executive Risk Report saved to '{save_path}'")
    return report_text
