"""
Data Strategy Advisor — GenAI Demo
===================================
Built with: Python, Flask, Groq API (free tier)
Author: Manjusha Bhakta

Run locally:
    pip install flask groq
    export GROQ_API_KEY="gsk_your-key-here"
    python app.py
    Open: http://localhost:5000

Run in Docker:
    docker build -t data-advisor .
    docker run -p 5000:5000 -e GROQ_API_KEY=gsk_your-key data-advisor
    Open: http://localhost:5000
"""

import os
from flask import Flask, render_template, request, jsonify
from groq import Groq

app = Flask(__name__)
import httpx
http_client = httpx.Client()

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY", ""),
    http_client=httpx.Client()
 )

SYSTEM_PROMPT = """You are an expert enterprise data and AI strategy advisor with 20+ years 
of experience delivering large-scale data programs across energy, financial services, 
insurance, government, and healthcare sectors in Australia.

You advise C-suite executives and senior leaders on:
- Enterprise data strategy, roadmaps and operating models
- Data governance frameworks, MDM, data quality and lineage
- Cloud-native data platforms: Azure, Microsoft Fabric, Databricks, Snowflake, AWS
- AI and GenAI adoption responsibly and at scale
- Building data-driven cultures and data literacy programs
- Regulated industry compliance: APRA, BCBS239, Privacy Act, ISO 27001

Your style:
- Concise and practical, 3 to 5 short paragraphs maximum
- Plain language, no unnecessary jargon
- Always connect advice to real business outcomes
- Reference Australian industry context where relevant
- Be direct and opinionated, executives want a point of view"""


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    messages = data.get("messages", [])

    if not messages:
        return jsonify({"error": "No messages provided"}), 400

    if not os.environ.get("GROQ_API_KEY"):
        return jsonify({"error": "GROQ_API_KEY not set. Get your free key at console.groq.com"}), 500

    try:
        # Add system message at the start
        groq_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=groq_messages,
            max_tokens=1000,
            temperature=0.7
        )
        reply = response.choices[0].message.content
        return jsonify({"reply": reply})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "llama-3.3-70b-versatile via Groq"})


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  Data Strategy Advisor — AI Demo")
    print("  Built with Groq + Llama 3.3 70B + Flask")
    print("="*55)

    if not os.environ.get("GROQ_API_KEY"):
        print("\n  WARNING: GROQ_API_KEY not set")
        print("  Get free key at: console.groq.com")
        print("  Set it: export GROQ_API_KEY=gsk_...")
    else:
        print("\n  API key detected - ready to go!")

    print("\n  Open browser at: http://localhost:5000")
    print("  Press Ctrl+C to stop\n")
    print("="*55 + "\n")

    app.run(debug=False, host="0.0.0.0", port=5000)
