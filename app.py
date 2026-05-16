"""
app.py - RAG Chatbot using HuggingFace embeddings + Groq LLM.
Run with: python app.py then open http://localhost:5000
"""

import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from groq import Groq

load_dotenv()

app = Flask(__name__)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
chat_history = []

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = PineconeVectorStore(
    index_name=os.getenv("PINECONE_INDEX_NAME", "rag"),
    embedding=embeddings,
)
print("Ready!")

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RAG Chatbot</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0;
         height: 100vh; display: flex; flex-direction: column; align-items: center; justify-content: center; }
  h1 { font-size: 1.5rem; font-weight: 700; margin-bottom: 1rem; color: #7dd3fc; }
  #chat-box { width: 700px; max-width: 95vw; background: #1e293b; border-radius: 12px;
              padding: 1rem; height: 420px; overflow-y: auto; margin-bottom: 1rem;
              display: flex; flex-direction: column; gap: 0.75rem; }
  .msg { max-width: 82%; padding: 0.65rem 1rem; border-radius: 10px; font-size: 0.92rem; line-height: 1.6; }
  .user { background: #2563eb; align-self: flex-end; color: #fff; }
  .bot  { background: #334155; align-self: flex-start; color: #e2e8f0; }
  .source { font-size: 0.75rem; color: #94a3b8; margin-top: 0.4rem; }
  #input-row { display: flex; gap: 0.5rem; width: 700px; max-width: 95vw; }
  #user-input { flex: 1; padding: 0.7rem 1rem; border-radius: 8px; border: none;
                background: #1e293b; color: #e2e8f0; font-size: 0.95rem; outline: 1px solid #334155; }
  #user-input:focus { outline: 1px solid #7dd3fc; }
  button { padding: 0.7rem 1.4rem; background: #2563eb; color: white; border: none;
           border-radius: 8px; cursor: pointer; font-weight: 600; }
  button:hover { background: #1d4ed8; }
</style>
</head>
<body>
<h1>RAG Document Chatbot</h1>
<div id="chat-box">
  <div class="msg bot">Hello! Ask me anything about your documents!</div>
</div>
<div id="input-row">
  <input id="user-input" type="text" placeholder="Ask a question..." />
  <button id="send-btn">Send</button>
</div>
<script>
  var input = document.getElementById('user-input');
  var btn = document.getElementById('send-btn');
  var chatBox = document.getElementById('chat-box');

  function addMsg(text, cls) {
    var d = document.createElement('div');
    d.className = 'msg ' + cls;
    d.innerHTML = text;
    chatBox.appendChild(d);
    chatBox.scrollTop = chatBox.scrollHeight;
    return d;
  }

  function sendMessage() {
    var text = input.value.trim();
    if (!text) return;
    input.value = '';
    addMsg(text, 'user');
    var thinking = addMsg('Thinking...', 'bot');

    fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: text})
    })
    .then(function(res) { return res.json(); })
    .then(function(data) {
      chatBox.removeChild(thinking);
      var answer = data.answer.split('\n').join('<br>');
      var src = data.sources && data.sources.length > 0
        ? '<div class="source">Source: ' + data.sources.join(', ') + '</div>'
        : '';
      addMsg(answer + src, 'bot');
    })
    .catch(function() {
      chatBox.removeChild(thinking);
      addMsg('Error: Could not get a response.', 'bot');
    });
  }

  btn.addEventListener('click', sendMessage);
  input.addEventListener('keydown', function(e) {
    if (e.key === 'Enter') sendMessage();
  });
</script>
</body>
</html>"""


@app.route("/")
def index():
    return HTML


@app.route("/chat", methods=["POST"])
def chat():
    global chat_history
    data = request.get_json()
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400

    docs = vectorstore.similarity_search(question, k=4)
    context = "\n\n".join([doc.page_content for doc in docs])

    messages = [{
        "role": "system",
        "content": (
            "You are a helpful assistant. Answer ONLY based on the document context below. "
            "If the answer is not in the context, say: I don't have enough information in the documents to answer that.\n\n"
            "Context:\n" + context
        )
    }]

    for turn in chat_history[-3:]:
        messages.append({"role": "user", "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})

    messages.append({"role": "user", "content": question})

    completion = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0,
        max_tokens=1024,
    )
    answer = completion.choices[0].message.content
    chat_history.append({"user": question, "assistant": answer})

    sources = []
    for doc in docs:
        src = os.path.basename(doc.metadata.get("source", ""))
        if src and src not in sources:
            sources.append(src)

    return jsonify({"answer": answer, "sources": sources})


@app.route("/reset", methods=["POST"])
def reset():
    global chat_history
    chat_history = []
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    print("RAG Chatbot running at http://localhost:5000")
    app.run(debug=True, port=5000)
