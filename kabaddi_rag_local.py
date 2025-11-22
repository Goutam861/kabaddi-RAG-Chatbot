# kabaddi_rag_local.py
import os
import csv
import json
import logging
import schedule
import time
import threading
import gradio as gr
import re
from typing import List, Any

# ---- Logging Setup ----
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S"
)

# ---- CSV Knowledge Base ----
CSV_FILE = "kabaddi_full_info.csv"
kabaddi_index = {}

def ensure_csv_exists():
    """Creates a sample Kabaddi CSV if it doesn't exist."""
    if not os.path.exists(CSV_FILE):
        logging.warning("CSV not found — creating sample Kabaddi knowledge CSV.")
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "question", "answer", "topic"])
            writer.writerows([
                ["K001", "What is Kabaddi?", 
                 "Kabaddi is a contact team sport originating in India where players tag opponents and return to their half.", 
                 "Basics"],
                ["K002", "How many players are there in a Kabaddi team?", 
                 "Each team has seven players on the court and five substitutes.", 
                 "Team Composition"],
                ["K003", "What is a raid in Kabaddi?", 
                 "A raid is when an offensive player crosses into the opponent’s half to tag defenders and return safely.", 
                 "Gameplay"],
                ["K004", "What is a super tackle?", 
                 "When three or fewer defenders tackle a raider successfully, it’s called a super tackle and gives 2 points.", 
                 "Defense"],
                ["K005", "Who governs Kabaddi internationally?", 
                 "The International Kabaddi Federation (IKF) governs Kabaddi worldwide.", 
                 "Organization"],
                ["K006", "What are the basic rules of Kabaddi?", 
                 "Players must chant ‘Kabaddi’ while raiding, tag defenders, and return before running out of breath.", 
                 "Rules"],
                ["K007", "How is Kabaddi scored?", 
                 "Each successful tag or tackle gives 1 point. All-out and bonus points add extra.", 
                 "Scoring"],
                ["K008", "What is an all-out?", 
                 "When all players of a team are out, the opponent gets 2 bonus points and revives all players.", 
                 "Gameplay"],
                ["K009", "What is the Pro Kabaddi League (PKL)?", 
                 "PKL is a professional Kabaddi league in India launched in 2014 featuring franchise teams.", 
                 "League"],
                ["K010", "Who are famous Kabaddi players?", 
                 "Pardeep Narwal, Ajay Thakur, Manjeet Chhillar, Deepak Niwas Hooda, and Fazel Atrachali.", 
                 "Players"],
                ["K011", "What is the duration of a Kabaddi match?", 
                 "A Kabaddi match lasts 40 minutes with two halves of 20 minutes and a 5-minute break.", 
                 "Timing"],
                ["K012", "What is a bonus line in Kabaddi?", 
                 "A line near the baulk line giving raiders a bonus point under certain conditions.", 
                 "Gameplay"],
                ["K013", "When was Kabaddi added to the Asian Games?", 
                 "Kabaddi was included in the Asian Games in 1990.", 
                 "History"],
                ["K014", "What is the golden raid?", 
                 "A tie-breaking raid used when scores are level at full time.", 
                 "Gameplay"]
            ])
        logging.info("✅ Sample CSV created: kabaddi_full_info.csv")

def load_csv():
    ensure_csv_exists()
    global kabaddi_index
    try:
        with open(CSV_FILE, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            parsed = {}
            for r in reader:
                if not r:
                    continue
                kid = r.get("id")
                question = r.get("question") or ""
                answer = r.get("answer") or ""
                topic = r.get("topic") or ""
                if kid:
                    parsed[kid.strip()] = {
                        "question": question.strip(),
                        "answer": answer.strip(),
                        "topic": topic.strip()
                    }
            kabaddi_index = parsed
            logging.info("📄 Loaded %d Kabaddi entries from CSV.", len(kabaddi_index))
    except Exception as e:
        logging.error("❌ Failed to load CSV: %s", e)
        kabaddi_index = {}

def update_index():
    logging.info("🔄 Rebuilding local CSV index...")
    load_csv()
    logging.info("✅ Index ready. Entries: %d", len(kabaddi_index))

# ---- Chat History ----
HISTORY_FILE = "kabaddi_chat_history.json"

def normalize_history(raw: Any) -> List[List[str]]:
    if not raw:
        return []
    out = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                out.append([str(item[0]), str(item[1])])
            elif isinstance(item, dict):
                if 'user' in item and 'assistant' in item:
                    out.append([str(item['user']), str(item['assistant'])])
    return out

def load_history() -> List[List[str]]:
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return normalize_history(raw)
    except Exception:
        return []

def save_history(history: List[List[str]]):
    try:
        out = [{"user": h[0], "assistant": h[1] if len(h) > 1 else ""} for h in history]
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.error("❌ Failed to save history: %s", e)

# ---- Local Q&A Logic ----
def simple_similarity(a: str, b: str) -> float:
    wa = set(re.findall(r"\w+", a.lower()))
    wb = set(re.findall(r"\w+", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(1, len(wa | wb))

def answer_question_local(user_text: str, top_k_context: int = 3) -> str:
    text = user_text or ""
    sims = []
    for kid, v in kabaddi_index.items():
        combined = f"{v.get('question','')} {v.get('answer','')}"
        sim = simple_similarity(text, combined)
        sims.append((kid, sim, v))
    sims_sorted = sorted(sims, key=lambda x: x[1], reverse=True)[:top_k_context]
    
    if not sims_sorted:
        return "🤔 I couldn’t find an answer in my Kabaddi knowledge base."
    
    top_id, top_sim, top_item = sims_sorted[0]
    if top_sim < 0.15:
        return "⚠️ I’m not sure about that. Try rephrasing your Kabaddi question."
    
    response = f"🏆 **Kabaddi Q&A (Local Knowledge)**\n\n"
    response += f"**Q:** {top_item['question']}\n"
    response += f"**A:** {top_item['answer']}\n"
    response += f"\n📘 Topic: {top_item['topic']} | 🔍 Similarity: {top_sim:.2f}"
    return response

# ---- Streaming Generator ----
def query_generator(user_input: str, chat_history: List[List[str]]):
    history = normalize_history(chat_history or [])
    history.append([user_input, ""])
    yield history, history, ""

    answer = answer_question_local(user_input)
    typed = ""
    for ch in answer:
        typed += ch
        history[-1][1] = typed
        yield history, history, ""
        time.sleep(0.005)

    save_history(history)
    yield history, history, ""

# ---- Scheduler ----
def scheduler_thread():
    try:
        schedule.every().day.at("02:00").do(update_index)
    except Exception as e:
        logging.warning("Scheduler setup failed: %s", e)
    while True:
        try:
            schedule.run_pending()
        except Exception as e:
            logging.warning("Scheduler run_pending error: %s", e)
        time.sleep(60)

# ---- Gradio UI ----
def launch_ui():
    update_index()
    initial_history = [
        ["Hi", "Hello! 👋 I’m your Kabaddi assistant. Ask me anything about Kabaddi!"]
    ]

    with gr.Blocks(title="Kabaddi Chatbot (Local RAG Simulator)") as demo:
        gr.Markdown("## 🏆 Kabaddi Knowledge Chatbot (Local RAG)")
        chatbot = gr.Chatbot(value=initial_history)
        inp = gr.Textbox(placeholder="Ask something about Kabaddi...")
        ask_btn = gr.Button("Ask")
        clear_btn = gr.Button("Clear Chat")

        ask_btn.click(fn=query_generator, inputs=[inp, chatbot], outputs=[chatbot, chatbot, inp])
        inp.submit(fn=query_generator, inputs=[inp, chatbot], outputs=[chatbot, chatbot, inp])

        def clear_history():
            save_history([])
            return []

        clear_btn.click(fn=clear_history, outputs=chatbot)

    demo.queue()
    demo.launch(server_name="0.0.0.0", share=True)

# ---- Main ----
if __name__ == "__main__":
    logging.info("🚀 Starting Kabaddi Chatbot (Local Simulator)...")
    t = threading.Thread(target=scheduler_thread, daemon=True)
    t.start()
    launch_ui()
