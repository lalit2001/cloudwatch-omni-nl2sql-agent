"""Attach OpenInference instrumentation to the tracer provider that the
AWS Distro for OpenTelemetry (ADOT) registers at startup.

Run the app under `opentelemetry-instrument` (see run.sh) so ADOT owns the
provider and exports spans to CloudWatch / X-Ray. Never create a second
TracerProvider here: OpenTelemetry only honours the first one registered.
"""
from openinference.instrumentation.anthropic import AnthropicInstrumentor
from opentelemetry import trace

_done = False


def init_tracing() -> None:
    global _done
    if _done:
        return
    AnthropicInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())
    _done = True


tracer = trace.get_tracer("supplychain-sql-agent")
