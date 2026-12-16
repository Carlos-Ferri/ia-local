"""Observabilidade OpenTelemetry integrada ao Arize Phoenix (padrão corporativo OTLP)."""

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from ia_local.config import Settings, get_settings

_INITIALIZED = False


def setup_observability(settings: Settings | None = None) -> bool:
    """Inicializa o TracerProvider OpenTelemetry apontando para o Arize Phoenix (idempotente)."""
    global _INITIALIZED
    if _INITIALIZED:
        return True

    cfg = settings or get_settings()
    if not cfg.observability_enabled or not cfg.phoenix_collector_endpoint:
        return False

    resource = Resource.create(
        {
            "service.name": cfg.otel_service_name,
            "openinference.project.name": cfg.otel_service_name,
            "deployment.environment": cfg.app_env,
        }
    )
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=cfg.phoenix_collector_endpoint, timeout=5)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _INITIALIZED = True
    return True


def flush_observability(timeout_millis: int = 5000) -> None:
    """Força envio dos spans pendentes (útil ao encerrar execuções CLI / avaliação)."""
    provider = trace.get_tracer_provider()
    force_flush = getattr(provider, "force_flush", None)
    if callable(force_flush):
        force_flush(timeout_millis)


def get_tracer(name: str = "ia_local") -> trace.Tracer:
    """Retorna um tracer OpenTelemetry pronto para criar spans customizados."""
    return trace.get_tracer(name)
