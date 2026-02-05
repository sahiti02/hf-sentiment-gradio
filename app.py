import gradio as gr
from transformers import pipeline

# Pretrained sentiment model from Hugging Face
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

def predict(text: str):
    text = (text or "").strip()
    if not text:
        return {"error": "Please enter some text."}

    result = classifier(text)[0]
    return {
        "label": result["label"],
        "score": round(float(result["score"]), 4)
    }

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=4, placeholder="Type something..."),
    outputs=gr.JSON(label="Prediction"),
    title="Hugging Face Sentiment Analyzer",
    description="A tiny project using Transformers + Gradio."
)

if __name__ == "__main__":
    demo.launch()

