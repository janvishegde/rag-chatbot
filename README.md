# RAG Chatbot — AI Project

An intelligent, context-aware chatbot built using the **Retrieval-Augmented Generation (RAG)** architecture with LangChain, OpenAI, and Pinecone.

---

## 📁 Project Structure

```
rag-chatbot/
├── app.py              # Main Flask application (RAG chatbot)
├── ingest.py           # Script to load PDFs into Pinecone
├── requirements.txt    # Python dependencies
├── Dockerfile          # Docker configuration
├── .env                # API keys (DO NOT commit to Git)
├── .env.example        # Safe template for .env
├── .gitignore          # Excludes .env and venv
├── docs/               # Place your PDF files here
└── s3-site/
    └── index.html      # Static site for AWS S3 hosting
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.11+
- OpenAI API key
- Pinecone API key

### Steps

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd rag-chatbot

# 2. Create and activate virtual environment
py -3.11 -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
copy .env.example .env
# Edit .env and add your API keys

# 5. Add PDF files to the docs/ folder, then ingest:
python ingest.py

# 6. Run the chatbot
python app.py
# Open http://localhost:5000
```

---

## 🚀 Usage

1. Place your PDF documents inside the `docs/` folder.
2. Run `python ingest.py` to embed and upload them to Pinecone.
3. Run `python app.py` and open `http://localhost:5000`.
4. Type your question in the chat interface and press Send.

---

## 🏗️ Methodology

### Embedding Model
- **Model**: `text-embedding-ada-002` (OpenAI)
- **Dimensions**: 1536
- **Why**: Industry-standard, high-accuracy, cost-effective for semantic search.

### Vector Database
- **Database**: Pinecone (Serverless, AWS us-east-1)
- **Similarity Metric**: Cosine similarity
- **Why**: Managed, scalable, and integrates natively with LangChain.

### RAG Architecture
1. **Ingestion**: PDFs are loaded → split into 1000-character chunks (200 overlap) → embedded → stored in Pinecone.
2. **Retrieval**: User query is embedded → top 4 similar chunks retrieved from Pinecone.
3. **Generation**: Retrieved chunks + query sent to GPT-3.5-turbo → answer generated.
4. **Memory**: `ConversationBufferMemory` maintains multi-turn conversation context.

---

## 🐳 Docker

```bash
# Build image
docker build -t rag-chatbot .

# Run container
docker run -p 5000:5000 --env-file .env rag-chatbot

# Push to Docker Hub
docker tag rag-chatbot <your-dockerhub-username>/rag-chatbot
docker push <your-dockerhub-username>/rag-chatbot
```

---

## ☁️ DevOps — AWS S3 Static Hosting

1. Create S3 bucket → disable "Block all public access"
2. Enable Static Website Hosting → set `index.html` as index document
3. Enable Bucket Versioning
4. Apply Bucket Policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Sid": "PublicReadGetObject",
    "Effect": "Allow",
    "Principal": "*",
    "Action": "s3:GetObject",
    "Resource": "arn:aws:s3:::YOUR-BUCKET-NAME/*"
  }]
}
```

5. Upload `s3-site/index.html`

---

## 🖥️ DevOps — AWS EC2 + Nginx

```bash
# After SSH into EC2 instance:
sudo apt update
sudo apt install nginx -y
sudo systemctl start nginx
sudo systemctl enable nginx

# Modify the default page
echo "<h1>Hello from EC2</h1>" | sudo tee /var/www/html/index.html
```

---

## 🔐 Security

- All API keys are stored in a `.env` file.
- `.env` is listed in `.gitignore` and is **never** committed to version control.
- Use `.env.example` as a safe reference template.

---

## 📊 Suggested Datasets

- Medical research papers (PDF)
- Corporate HR policy documents
- Textbook chapters
