from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import torch
import uuid

from model_loader import model, processor

app = Flask(__name__)
CORS(app)


MAX_TURNS = 6

# =============================
# SESSION MEMORY
# =============================
sessions = {}


def get_or_create_session(session_id):
    if not session_id or session_id not in sessions:
        sid = str(uuid.uuid4())
        sessions[sid] = {"history": [], "image": None}
        return sid
    return session_id


# =============================
# PROMPT BUILDER (HF STYLE)
# =============================
def build_prompt(history, has_image):
    system_text = "Anda adalah asisten medis. Jawablah dengan sopan dan logis."
    prompt = system_text + "\n\n"

    for i, msg in enumerate(history):
        if msg["role"] == "user":
            if i == 0 and has_image:
                prompt += "USER: <image>\n" + msg["content"] + "\n"
            else:
                prompt += "USER: " + msg["content"] + "\n"
        else:
            prompt += "ASSISTANT: " + msg["content"] + "\n"

    prompt += "ASSISTANT:"
    return prompt


# =============================
# CHAT ENDPOINT
# =============================
@app.route("/chat", methods=["POST"])
def chat():
    user_text = request.form.get("prompt")
    session_id = request.form.get("session_id")

    if not user_text:
        return jsonify({"error": "Prompt tidak boleh kosong"}), 400

    session_id = get_or_create_session(session_id)
    session = sessions[session_id]

    # ---- image
    if "image" in request.files:
        try:
            image = Image.open(request.files["image"]).convert("RGB")
            session["image"] = image
        except :pass

    session["history"].append({"role": "user", "content": user_text})
    session["history"] = session["history"][-MAX_TURNS:]

    has_image = session["image"] is not None
    prompt = build_prompt(session["history"], has_image)

    if has_image:
        # Mode Gambar: Kirim Teks + Gambar
        inputs = processor(text=prompt, images=session["image"], return_tensors="pt").to(model.device)
    else:
        # Mode Teks Saja (Murni LLM): JANGAN kirim images=None atau apapun, cukup text saja!
        inputs = processor(text=prompt, return_tensors="pt").to(model.device)

    try:

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
            )

        decoded = processor.decode(output[0], skip_special_tokens=True)
        response = decoded.split("ASSISTANT:")[-1].strip()
        
        if not response:
            response = "Saya membutuhkan informasi tambahan."

        session["history"].append({"role": "assistant", "content": response})

        return jsonify({"response": response, "session_id": session_id})

    except Exception:
        import traceback

        traceback.print_exc()
        return jsonify({"error": "Inference error"}), 500


if __name__ == "__main__":
    print("🚀 LLaVA API running on :8000")
    app.run(host="0.0.0.0", port=8000, debug=True, use_reloader=False)
