"""RAG answer generation for the online demo: the prompts of pipeline/rag.py, unchanged.
The Groq key comes ONLY from the environment variable GROQ_API_KEY (set it in the Render dashboard).
"""
import os
import re
import time

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 2000

NOT_FOUND = "The retrieved records do not contain enough information to answer this question."

RAG_SYSTEM_PROMPT = f"""You are an agricultural knowledge assistant for crop pest and disease management.

Use ONLY the retrieved records given in the user message.

STRICT RULES:
1. Answer only about the pest or disease asked in the question, and pay attention to the time or crop stage in the question.
2. Never transfer treatment advice from another pest or disease.
3. Do not invent temperatures, chemicals, dosages, treatments, or preventive measures.
4. Every factual recommendation must be supported by the retrieved records.
5. Cite the record ID in square brackets after each recommendation, for example [226_2].
6. If the records answer only part of the question (for example they give the control measures but do not name the month asked), answer the part they support and say in one sentence which part the records do not cover.
7. Only if none of the records is about the pest or disease asked, reply exactly: "{NOT_FOUND}"
8. Do not use outside agricultural knowledge."""

RAG_USER_TEMPLATE = """Question: {question}

Retrieved records:
{context}

Write a concise answer using only these records, and cite the record IDs."""

CONTEXT_TEMPLATE = """[{source_doc}] (similarity score {score})
Pest/disease: {disease}
Time/stage: {time}
Text: {answer}"""

LLM_ONLY_SYSTEM_PROMPT = """You are an agricultural knowledge assistant.

Answer the user's agricultural question using your general knowledge, without access to any external retrieved documents.

STRICT RULES:
1. Answer the specific disease or pest in the question.
2. Do not invent exact pesticide dosages or chemical recommendations when uncertain.
3. Clearly state when you do not know something.
4. Do not pretend that you consulted any documents.
5. Provide a concise and relevant answer."""


def format_context(hits):
    blocks = []
    for h in hits:
        answer = h["text"].split("Answer:", 1)[-1].strip()
        blocks.append(CONTEXT_TEMPLATE.format(source_doc=h["source_doc"], score=h["score"],
                                              disease=h["disease"], time=h["time"], answer=answer))
    return "\n\n".join(blocks)


_client = None


def client():
    global _client
    if _client is None:
        if not LLM_API_KEY:
            raise RuntimeError("No API key: set the environment variable GROQ_API_KEY (Render: Environment tab).")
        from openai import OpenAI
        _client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    return _client


def clean(text):
    """gpt-oss cites as 【226_2】; turn that into [226_2]. Also drop a <think> block (DeepSeek-R1)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"<think>.*\Z", "", text, flags=re.S)        # thinking cut off: no answer was written
    return re.sub(r"【([^】]+)】", r"[\1]", text).strip()


def chat(system, user, retries=4):
    llm = client()                                   # fails at once if the key is missing
    extra = {}
    if "gpt-oss" in LLM_MODEL:                     # reasoning model: keep its hidden thinking short,
        extra["reasoning_effort"] = "low"            # or it can use all the tokens and return nothing
    tokens = LLM_MAX_TOKENS
    for attempt in range(retries):
        try:
            r = llm.chat.completions.create(
                model=LLM_MODEL, temperature=LLM_TEMPERATURE, max_tokens=tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
            text = clean(r.choices[0].message.content)
            if text or attempt == retries - 1:
                return text
            tokens *= 2                              # empty answer: try once more with more room
            print("  empty answer, trying again with a bigger token limit...")
        except Exception as e:                       # rate limit on the free tier -> wait and retry
            if attempt == retries - 1:
                raise
            wait = 20 * (attempt + 1)
            print(f"  LLM error ({type(e).__name__}), waiting {wait}s and trying again...")
            time.sleep(wait)


def rag_answer(question, hits):
    user = RAG_USER_TEMPLATE.format(question=question, context=format_context(hits))
    return chat(RAG_SYSTEM_PROMPT, user)


def llm_only_answer(question):
    return chat(LLM_ONLY_SYSTEM_PROMPT, question)
