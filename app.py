import gradio as gr
from rag import retrieve, generate_answer
import numpy as np

# Simple responses
simple_responses = {
    "hi": "Hello! 👋 Ask me any medical question!",
    "hello": "Hi there! 🩺 What would you like to know?",
    "hey": "Hey! How can I help you today?",
    "thanks": "You're welcome! 😊",
    "thank you": "Happy to help! 🩺",
}

def medbot_response(question):
    q_lower = question.lower().strip()
    
    # Simple greetings
    if q_lower in simple_responses:
        return simple_responses[q_lower], "No sources needed."

    # RAG pipeline
    results = retrieve(question, k=5)
    context = "\n\n---\n\n".join([r['text'] for r in results])
    answer = generate_answer(context, question)

    # Format sources
    sources_text = ""
    for i, r in enumerate(results, 1):
        bar = "█" * int(r['relevance'] * 12)
        sources_text += f"🔹 Source {i} | Relevance: {r['relevance']:.0%} {bar}\n"
        sources_text += f"  {r['text'][:250]}...\n\n"

    return answer, sources_text

# =======================
# Elegant Gradio UI
# =======================
with gr.Blocks(
    title="🩺 MedBot - Medical Research Chatbot",
    theme=gr.themes.Monochrome(
        primary_hue="blue",
        secondary_hue="teal",
        font="Source Sans Pro"
    )
) as demo:
    # Header
    gr.Markdown("""
    <h1 style="text-align:center; color:#1E90FF;">🩺 MedBot</h1>
    <p style="text-align:center; font-size:18px;">
    Your AI medical research assistant powered by PubMed.
    </p>
    <hr>
    """)

    # Input + Output
    with gr.Row():
        with gr.Column(scale=1):
            question_input = gr.Textbox(
                label="Ask your medical question",
                placeholder="e.g., What are the symptoms of diabetes?",
                lines=3
            )
            ask_btn = gr.Button("Ask 🧠", variant="primary")
        with gr.Column(scale=2):
            answer_output = gr.Textbox(
                label="Answer",
                interactive=False,
                placeholder="The answer will appear here...",
                lines=8
            )
            sources_output = gr.Textbox(
                label="Retrieved Research Sources",
                interactive=False,
                lines=12,
                placeholder="Top relevant research chunks will appear here..."
            )

    # Button click
    ask_btn.click(
        fn=medbot_response,
        inputs=question_input,
        outputs=[answer_output, sources_output]
    )

demo.launch()
