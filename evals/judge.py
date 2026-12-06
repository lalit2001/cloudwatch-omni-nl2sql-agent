"""LLM judge, run as its own process so its telemetry never mixes with the agent's.

Started by evals/run_eval.py through `./run.sh judge`, which sets
service.name=$JUDGE_AGENT_NAME. In Omni the judge appears as a separate agent, so the
SQL agent's trace count, tokens and latency only reflect real agent work, while the
judge's own cost, latency and drift stay visible.

Each score is still attached to the *agent's* trace and session (from the job record).

Usage (normally invoked by run_eval):
  ./run.sh judge <jobs.jsonl> <scores.jsonl> [--no-cloud] [--run-id ID]
"""
import argparse
import asyncio
import json
import os

import anthropic
from openinference.instrumentation import using_session
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes

from app.config import AGENT_NAME, LLM_BASE_URL, LLM_KEY, LLM_MODEL
from app.tracing import init_tracing, tracer
from evals.publisher import Publisher

init_tracing()  # attach the OpenInference Anthropic instrumentor before creating the client
client = anthropic.AsyncAnthropicFoundry(api_key=LLM_KEY, base_url=LLM_BASE_URL)

JUDGE_PROMPT = """You grade a data analyst's answer to a business question.
Question: {question}
Ground-truth query result (columns {cols}): {rows}
Analyst answer:
<answer>
{answer}
</answer>
Score 1 if every number and entity the answer states is supported by the ground-truth result and the
answer addresses the question; 0.5 if mostly right with a minor error or omission; 0 if it states wrong
numbers, misses the core of the question, or invents data.
Reply with JSON only: {{"score": <0|0.5|1>, "reason": "<one sentence>"}}"""


async def judge_one(job: dict, pub: Publisher) -> dict:
    # The judge's own trace: an AGENT span under the judge's service.name, in its own session,
    # linked to the trace it scored via attributes.
    with using_session(f"judge-{job['run_id']}"), tracer.start_as_current_span(AGENT_NAME) as span:
        span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.AGENT.value)
        span.set_attribute(SpanAttributes.SESSION_ID, f"judge-{job['run_id']}")
        span.set_attribute(SpanAttributes.INPUT_VALUE, job["question"])
        span.set_attribute("eval.case_id", job["case_id"])
        span.set_attribute("eval.target.service", job["service"])
        span.set_attribute("eval.target.trace_id", job["trace_id"])
        span.set_attribute("eval.target.session_id", job["session_id"])
        target = dict(service=job["service"], session_id=job["session_id"], trace_id=job["trace_id"])
        try:
            msg = await client.messages.create(
                model=LLM_MODEL, max_tokens=1000,
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                    question=job["question"], cols=job["ref_columns"],
                    rows=json.dumps(job["ref_rows"][:50]), answer=job["answer"])}],
            )
            text = "".join(b.text for b in msg.content if b.type == "text").strip()
            data = json.loads(text[text.find("{"): text.rfind("}") + 1])
            score, reason = float(data["score"]), data["reason"]
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, json.dumps(data))
            span.set_attribute("eval.score", score)
            pub.publish(**target, name="AnswerFaithfulness", score=score, explanation=reason, eval_type="llm_judge")
            return {"case_id": job["case_id"], "score": score, "reason": reason}
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:500]
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, err)
            pub.publish(**target, name="AnswerFaithfulness", eval_type="llm_judge", error=err)
            return {"case_id": job["case_id"], "score": None, "reason": err}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("scores")
    ap.add_argument("--no-cloud", action="store_true")
    ap.add_argument("--run-id", default="manual")
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()

    jobs = [json.loads(l) for l in open(args.jobs) if l.strip()]
    pub = Publisher(cloud=not args.no_cloud, run_id=args.run_id, stream_prefix="judge-run")
    sem = asyncio.Semaphore(args.concurrency)

    async def bounded(job):
        async with sem:
            return await judge_one(job, pub)

    results = await asyncio.gather(*(bounded(j) for j in jobs))
    with open(args.scores, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"judge ({os.environ.get('AGENT_NAME')}): scored {sum(r['score'] is not None for r in results)}/{len(results)}")


if __name__ == "__main__":
    asyncio.run(main())
