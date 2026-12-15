# Hearth Fibre Help Centre Answer Bot

A retrieval-augmented question answering prototype for a broadband help centre. The goal is to answer using documented policies, cite the supporting articles and abstain when evidence is insufficient.

## Setup

Run from the project root with Python and uv. Keep the supplied `ml3-help-centre-answer-bot/` folder unchanged. It contains `articles/` and `questions.csv`.

```bash
uv sync
uv add streamlit google-genai
```

Create `.env` locally with `GEMINI_API_KEY` and `GEMINI_MODEL` set to an available Gemini text-generation model. Do not commit credentials. The first MiniLM initialization needs a model download unless cached.

```bash
uv run retrieval.py
uv run generation.py
uv run main.py
uv run verify.py
uv run streamlit run app.py
```

The batch runner writes `answers.csv` in the project root with the required `id,answer,article_ids` columns. Article IDs are semicolon-separated. The terminal report distinguishes answered, unanswerable and processing-error counts. The UI supports individual questions and viewing/downloading batch output.

## Pipeline and decisions

- `ingestion.py`: parse all 40 Markdown articles into Python dictionaries preserving IDs, titles, dates and text. A curated version mapping excludes A02, A09 and A29 from retrieval while retaining their records. Dates alone are not a reliable measure of policy validity.
- `embeddings.py`: encode title and full article text with `all-MiniLM-L6-v2`; normalize the 384-dimensional vectors. Short articles are kept intact to preserve conditions and exceptions.
- `retrieval.py`: use normalized-vector dot products for cosine similarity, plus BM25 keyword ranking. Combine ranks with reciprocal rank fusion (RRF), then return five articles. With 37 active articles, brute-force vector search is inexpensive and does not require a separate vector database.
- `generation.py`: send each question and retrieved articles in an independent Gemini request with grounding rules and a structured answer schema. Reject citation IDs outside the retrieved set and answers marked supported without citations. The model should abstain rather than invent policy or claim to take account actions.
- `main.py`: build indexes once, process all questions and export the submission CSV.
- `app.py`: Streamlit calls the existing Python pipeline directly; cached resources avoid repeated model initialization.

## Design note: 30,000 customer chats per day

- Scale stateless request handlers behind a load balancer based on peak arrival rate and measured latency, not daily volume alone. Apply bounded concurrency, timeouts, rate limits and backoff for the LLM provider.
- Precompute and cache article embeddings, maintain a versioned retrieval index and invalidate cached responses whenever relevant policy changes. Use indexed vector search only if the knowledge base becomes large enough to justify it.
- Require a policy owner to approve changes and supersession mappings. Atomically publish the current index and retain old versions for audits, not for current-policy answers.
- Enforce grounding and citation checks; escalate missing or contradictory evidence and requests for unauthorized commitments to human support. Log retrieved source IDs, versions and answer status without unnecessary personal data.
- Monitor request latency, provider failures, cost, abstention rates and invalid citations. Sample real answers for human review against the cited text; track unsupported-claim and incorrect-policy rates, including confidently wrong answers.
- Maintain a labelled regression set covering direct questions, multi-article questions, outdated policies, unanswerable questions, numerical reasoning and prompt injection. Track retrieval recall, answer correctness, citation support and abstention precision/recall; require regression checks before release.

## Verification and limitations

Local smoke tests reported by the developer: ingestion returned 40 total and 37 active articles; embeddings had shape `(37, 384)`; A08 ranked first for the installation-fee query; Gemini returned a fee of Rs 500, waived for 6 or 12 months of prepayment, citing A08.

Run the complete batch and record the actual final counts from the terminal before submission. `verify.py` checks the CSV structure, question coverage, citation IDs and detected error placeholders. These checks do not establish factual correctness. Review generated answers against the articles, especially multi-source questions and unsupported promises. Retrieval may miss necessary evidence; a valid citation ID is not proof that every claim is entailed. Prompt instructions reduce but do not eliminate hallucinations or prompt injection. The version mapping is manually reviewed, and the prototype has not been load-tested for production scale.
