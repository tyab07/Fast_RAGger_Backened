<a href="https://muhammad-tayyab-portfolio-omega.vercel.app/projects/fast-ragger/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/cover-dark.svg">
    <img width="100%" src="./docs/cover-light.svg" alt="FAST_RAGger API — Retrieval systems">
  </picture>
</a>

[Project overview](https://muhammad-tayyab-portfolio-omega.vercel.app/projects/fast-ragger/) · [Engineering article](https://muhammad-tayyab-portfolio-omega.vercel.app/notes/testing-campus-rag/) · [Portfolio](https://muhammad-tayyab-portfolio-omega.vercel.app/) · [GitHub profile](https://github.com/tyab07)

# FAST_RAGger · Retrieval and chat API

The Python service behind the [FAST_RAGger React client](https://github.com/tyab07/Fast_RAGger). It searches FAST-NUCES documents by meaning and stores each signed-in student’s conversations in MongoDB.

## From question to answer

| Stage | Implementation |
| --- | --- |
| Prepare | [RAGService.py](RAGService.py) synchronizes text files from [Data/txtFiles](Data/txtFiles) when the service starts. |
| Embed | Sentence Transformers runs `all-MiniLM-L6-v2` locally. ChromaDB persists the vectors in `chroma_persistent_storage/`. |
| Retrieve | The service embeds the question and asks ChromaDB for five nearby passages. |
| Generate | The service sends a prompt with retrieved context to the configured model through OpenRouter. |
| Save | [MainService.py](MainService.py) stores chat messages in the MongoDB database `fastbot_db`. |

## Local setup

Use Python 3.11, a running MongoDB instance and an OpenRouter account. Install the [pinned packages](requirements.txt) in an isolated environment from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Create a local `.env`. Replace all placeholders before starting the service.

```dotenv
MONGO_URL=mongodb://127.0.0.1:27017
SECRET_KEY=<private-random-signing-key>
DS_KEY=<openrouter-api-key>
MODEL=<available-openrouter-model-id>
```

Keep the file private. Model calls can incur charges. Use documents and questions that you have permission to send to the provider.

```sh
python -m uvicorn MainService:app --reload --port 8000
```

The first startup may download the embedding model. Open [the interactive API docs](http://localhost:8000/docs) and check the startup log. The API can start even if retrieval initialization failed.

## First conversation in the API docs

1. Use `POST /auth/signup` with `fullName`, `email` and `password`.
2. Choose **Authorize** and enter the email in the username field. The form uses `POST /token`. The React client uses `POST /auth/login` with JSON.
3. Call `POST /chats/new` and copy the returned `id` into `chatId` below.
4. Send this body to `POST /chats/message`.

```json
{
  "chatId": "replace-with-returned-id",
  "content": "What should I know about FAST entry tests?"
}
```

The response includes the student message, the bot reply and the chat title. Use `GET /chats` to review the saved conversation.

## Check retrieval quality

Compare “Which tests can I submit?” with “What are the entry test requirements?” Review the [entry test document](Data/txtFiles/03_entry_tests.txt) alongside both answers. If you see **RAG unavailable**, check the embedding model, document directory and ChromaDB startup logs first.
