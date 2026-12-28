# Secure RAG Agent with Guardrails

A project by Janice Johnson. It shows two things together: AI agents and AI security.

It runs on plain Python. No extra packages. No API key. You can run it anywhere.

## What it does

### 1. Secure RAG agent
File: `secure_rag/rag.py`

- It searches my own text documents in the `data/` folder.
- It answers only from those documents.
- Every answer shows its source.
- If the answer is not in the documents, it says so. It will not guess.

### 2. Guardrails
File: `secure_rag/guardrails.py`

These follow the OWASP LLM Top 10 list.

- Prompt injection attacks are blocked.
- Documents are treated as data, never as instructions. See `data/poisoned_document_example.txt`.
- Private data is hidden. This includes email, phone, card numbers, Emirates ID and API keys.
- Only approved tools can run. Actions like sending email need human approval first.
- No citation means no answer.

### 3. Multi agent workflow
File: `secure_rag/agents.py`

Four agents work together:

Planner, then Researcher, then Writer, then Security Reviewer.

Every step is saved in an audit log.

## How to run it

```bash
python app.py demo
python app.py ask "What guardrails protect an AI agent?"
python app.py workflow "Summarise AI security guidance for a UAE internship"
python app.py workflow "Summarise the policy" --tool send_email
python -m unittest discover -s tests -v
```

All 7 tests pass. One test checks that an unapproved email action is blocked.

You can add your own documents. Just put text files in the `data/` folder.

## What I want to add next

1. Embeddings and a vector database, instead of TF-IDF keyword search.
2. A real LLM to write the final answer, using only the documents it found.
3. A stronger guardrail model, on top of these checks.
4. The same workflow rebuilt with LangGraph.
5. A simple web page with Streamlit, so people can try it online.

## Honest limitations

- The guardrails use patterns. They catch known attacks, not every new attack.
- TF-IDF matches keywords. It can miss questions that use different words.
- Answers are taken from the documents. They do not reason like an LLM yet.

## About me

I am a B.Tech AI and Data Science student and an AI and Automation Intern in Dubai.

- Portfolio: https://248jany.github.io/JaniceJohnson.portfolio/
- LinkedIn: https://www.linkedin.com/in/janice-johnson-a3318a355
