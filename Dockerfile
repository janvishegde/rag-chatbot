FROM python:3.9-slim

WORKDIR /app

# Install only what's needed - no torch/GPU
COPY requirements.txt .
RUN pip install --no-cache-dir \
    flask==3.1.1 \
    python-dotenv==1.1.0 \
    pinecone-client==5.0.1 \
    langchain==0.3.25 \
    langchain-community==0.3.24 \
    langchain-pinecone==0.2.0 \
    langchain-huggingface==0.1.2 \
    groq==0.23.1 \
    pypdf==5.4.0 \
    sentence-transformers==3.4.1 \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.2.2+cpu

COPY . .

EXPOSE 5000

CMD ["python", "app.py"]
