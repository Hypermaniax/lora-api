from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import torch
import uuid

from model_loader import model, processor

app = Flask(__name__)
CORS(app)

# =============================
# CONFIG
# =============================
SYSTEM_PROMPT = (
    "You are Dr. AI, a medical assistant. "
    "Analyze medical images carefully. "
    "Do not provide a definitive diagnosis. "
    "Suggest possible conditions and next medical steps."
)

MAX_TURNS = 6

# =============================
# SESSION MEMORY
# =============================
sessions = {}

def get_or_create_session(session_id):
    if not session_id or session_id not in sessions:
        sid = str(uuid.uuid4())
        sessions[sid] = {
            "history": [],
            "image": None
        }
        return sid
    return session_id

# =============================
# CHAT ENDPOINT
# =============================
@app.route("/chat", methods=["POST"])
def chat():
    user_text = request.form.get("prompt", "").strip()
    session_id = request.form.get("session_id")

    if not user_text:
        return jsonify({"error": "Prompt tidak boleh kosong"}), 400

    session_id = get_or_create_session(session_id)
    session = sessions[session_id]

    # ---------- IMAGE ----------
    if "image" in request.files:
        try:
            image = Image.open(request.files["image"]).convert("RGB")
            session["image"] = image
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    if session["image"] is None:
        return jsonify({"error": "Image wajib untuk LLaVA"}), 400

    # ---------- CHAT HISTORY ----------
    session["history"].append({
        "role": "user",
        "content": user_text
    })
    session["history"] = session["history"][-MAX_TURNS:]

    # ---------- BUILD LLaVA MESSAGES ----------
    messages = []

    # system prompt
    messages.append({
        "role": "system",
        "content": SYSTEM_PROMPT
    })

    for idx, msg in enumerate(session["history"]):
        if msg["role"] == "user":
            if idx == 0:
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": msg["content"]}
                    ]
                })
            else:
                messages.append({
                    "role": "user",
                    "content": msg["content"]
                })
        else:
            messages.append({
                "role": "assistant",
                "content": msg["content"]
            })

    try:
        # ---------- PROCESSOR (INI KUNCI UTAMA) ----------
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            images=session["image"]
        ).to(model.device)

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=500,
                do_sample=False
            )

        decoded = processor.decode(
            output[0],
            skip_special_tokens=True
        )

        response = decoded.split("ASSISTANT:")[-1].strip()
        if not response:
            response = "Saya membutuhkan informasi tambahan."

        session["history"].append({
            "role": "assistant",
            "content": response
        })

        return jsonify({
            "response": response,
            "session_id": session_id
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🚀 LLaVA API running on :8000")
    app.run(host="0.0.0.0", port=8000, debug=True, use_reloader=False)
