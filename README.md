# DochaT — Chat with Your PDFs

**DochaT** is an AI-powered document question-answering application that allows users to interact with their PDF documents through natural language conversations.

Built with **Streamlit, LangChain, Hugging Face, and FAISS**, the application transforms uploaded PDF documents into searchable vector representations, enabling users to ask questions and receive context-aware responses based on document content.

## Features

- **Multiple PDF Uploads:** Upload and process multiple PDF documents simultaneously.
- **PDF Text Extraction:** Extracts textual content from uploaded PDF files.
- **Intelligent Text Chunking:** Splits extracted content into smaller overlapping chunks to improve retrieval.
- **Semantic Search:** Converts document chunks into vector embeddings using Hugging Face's Instructor XL model.
- **Vector Similarity Search:** Uses FAISS to efficiently retrieve relevant document sections.
- **Conversational Question Answering:** Ask questions about uploaded documents using natural language.
- **Conversation Memory:** Maintains chat history to support contextual follow-up questions.
- **Interactive Interface:** Provides a Streamlit-based chat interface with custom-styled user and assistant messages.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Interactive web interface |
| LangChain | LLM orchestration and RAG pipeline |
| Hugging Face | Text embeddings and language model inference |
| Instructor XL | Document embedding generation |
| FAISS | Vector storage and similarity search |
| PyPDF2 | PDF text extraction |
| Hugging Face Hub | Access to hosted language models |
| python-dotenv | Environment variable management |

##  How It Works

DochaT follows a Retrieval-Augmented Generation (RAG) architecture.

### 1. Document Upload
Users upload one or more PDF documents through the Streamlit interface.

### 2. Text Extraction
PyPDF2 extracts textual content from each uploaded PDF.

### 3. Text Chunking
The extracted text is divided into smaller chunks using LangChain's `CharacterTextSplitter`.

- Chunk size: 1,000 characters
- Chunk overlap: 200 characters
- Separator: Newline (`\n`)

Overlapping chunks help preserve contextual continuity between document sections.

### 4. Embedding Generation
The text chunks are converted into numerical vector representations using the Hugging Face `hkunlp/instructor-xl` embedding model.

### 5. Vector Storage
FAISS indexes the generated embeddings, allowing efficient similarity-based retrieval of relevant document chunks.

### 6. Conversational Retrieval
When a user submits a question:

1. The question is passed to the conversational retrieval chain.
2. Relevant document chunks are retrieved from the FAISS vector store.
3. The retrieved context is provided to the language model.
4. The model generates a response based on the retrieved information.
5. Conversation memory maintains the chat history for contextual follow-up questions.


##  Getting Started

### Prerequisites

- Python 3.8+
- A Hugging Face account
- Hugging Face API access token

### 1. Clone the Repository

```bash
git clone https://github.com/SabaaN/Documents-Chat-.git

cd Documents-Chat-
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install streamlit python-dotenv PyPDF2 faiss-cpu
pip install langchain langchain-community
pip install sentence-transformers InstructorEmbedding
pip install huggingface-hub
```

**Note:** This project uses legacy LangChain imports and APIs. Depending on the installed package versions, you may need compatible LangChain dependencies to run the original implementation.

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
```

Replace `your_huggingface_token` with your Hugging Face access token.

Keep your `.env` file private and never commit API credentials to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

##  Usage

1. Launch the application.
2. Open the sidebar and upload one or more PDF documents.
3. Click the **Process** button to extract, chunk, embed, and index the document contents.
4. Enter a question in the chat input.
5. Receive AI-generated answers based on the uploaded documents.
6. Continue the conversation with follow-up questions.

##  RAG Architecture

```text
       PDF Documents
             |
             v
       Text Extraction
             |
             v
        Text Chunking
             |
             v
      Hugging Face
      Embeddings Model
             |
             v
        FAISS Index
             |
             |
User Question --> Conversational Retrieval
                         |
                         v
                  Relevant Context
                         |
                         v
                  Hugging Face LLM
                         |
                         v
                  Generated Answer
                         |
                         v
                   Chat Interface
```





---

*DochaT — Making document interaction conversational with AI.*
