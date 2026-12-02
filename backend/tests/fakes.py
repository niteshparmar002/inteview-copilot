"""Test doubles that speak the real provider wire formats."""

from __future__ import annotations

import json

import httpx


class FakeOllama:
    """httpx transport emulating the Ollama HTTP API."""

    def __init__(self, models=("llama3.2:3b",), answer="I would start by clarifying requirements.", json_handler=None):
        self.models = list(models)
        self.answer = answer
        self.json_handler = json_handler or (lambda schema, messages: {})
        self.requests: list[dict] = []
        self.down = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("refused", request=request)
        body = json.loads(request.content) if request.content else {}
        self.requests.append({"path": request.url.path, "body": body})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.9.0"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in self.models]})
        if request.url.path == "/api/chat":
            if body["model"] not in self.models:
                return httpx.Response(404, json={"error": f"model '{body['model']}' not found"})
            if body.get("stream"):
                words = self.answer.split(" ")
                lines = [json.dumps({"message": {"content": w + (" " if i < len(words) - 1 else "")}, "done": False}) for i, w in enumerate(words)]
                lines.append(json.dumps({"message": {"content": ""}, "done": True, "prompt_eval_count": 42, "eval_count": len(words), "model": body["model"]}))
                return httpx.Response(200, content="\n".join(lines).encode())
            out = self.json_handler(body.get("format"), body["messages"])
            return httpx.Response(200, json={"message": {"content": json.dumps(out)}, "done": True,
                                             "prompt_eval_count": 30, "eval_count": 12, "model": body["model"]})
        return httpx.Response(404, json={"error": "not found"})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def mock_json_handler(follow_up: str | None = "Can you give a concrete example?"):
    """Answers plan / evaluation / report requests based on the schema."""

    def handler(schema, messages):
        props = (schema or {}).get("properties", {})
        user = messages[-1]["content"]
        if "talkingPoints" in props:  # resume answer preparation
            return {"answer": "I built Interview Copilot to [metric].", "talkingPoints": ["local-first"],
                    "followUps": ["Why Tauri?"], "gaps": ["usage numbers"]}
        if "questions" in props and "about" in props["questions"]["items"]["properties"]:  # resume questions
            n = int(user.split("Write ")[1].split(" ")[0])
            return {"questions": [{"question": f"Tell me about resume item {i + 1}?", "about": "Interview Copilot",
                                   "kind": "project"} for i in range(n)]}
        if "questions" in props:
            n = int(user.split("Create ")[1].split(" ")[0])
            return {"questions": [{"question": f"Question {i + 1}: explain topic {i + 1}?", "topic": f"Topic {i % 2 + 1}",
                                   "expectedPoints": ["point a", "point b"]} for i in range(n)]}
        if "criteria" in props:
            good = "good answer" in user
            v = 8 if good else 4
            allow = "null if none" in messages[0]["content"]
            return {"criteria": {k: v for k in props["criteria"]["properties"]}, "score": v,
                    "strengths": ["clear"] if good else [], "weaknesses": [] if good else ["vague"],
                    "missingPoints": [] if good else ["point b"], "improvedAnswer": "A model answer.",
                    "followUpQuestion": follow_up if allow else None}
        if "studyPlan" in props:
            return {"technicalPerformance": "Solid on topic 1.", "communicationFeedback": "Well structured.",
                    "studyPlan": [{"topic": "Topic 2", "why": "lowest score", "actions": ["practice"]}]}
        return {}

    return handler


def openai_sse(deltas: list[str], usage=(10, 5)) -> bytes:
    events = [{"type": "response.created", "response": {"id": "r1"}}]
    events += [{"type": "response.output_text.delta", "delta": d} for d in deltas]
    events.append({"type": "response.completed", "response": {"model": "gpt-test", "usage": {"input_tokens": usage[0], "output_tokens": usage[1]}}})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
