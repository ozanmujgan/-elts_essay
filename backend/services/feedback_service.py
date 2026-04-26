import requests

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "mistral"

def generate_feedback(essay: str, overall_score: float):
    prompt = f"""
You are an IELTS writing feedback assistant.

The student's predicted overall band score is {overall_score}.

Using these writing dimensions as guidance:
- Task Response
- Coherence and Cohesion
- Lexical Resource
- Grammatical Range and Accuracy

Write feedback in exactly these sections:

Overall Comment:
Strengths:
Weaknesses:
Suggestions:

Keep it constructive and concise.
Do not use letter format.
Do not write greetings or signatures.

Essay:
{essay}
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()

    except Exception:
        return f"""Overall Comment:
This essay addresses the topic at a basic to moderate level.

Strengths:
The main opinion is understandable and the response stays related to the topic.

Weaknesses:
Some ideas need clearer development, and there are noticeable grammar and wording problems.

Suggestions:
Use more specific examples, improve sentence accuracy, and organize ideas more clearly."""