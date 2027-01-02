import functools
import importlib
from collections.abc import Callable
from typing import TypeVar

from parse_bench.inference.providers.base import Provider, ProviderConfigError
from parse_bench.schemas.pipeline import PipelineSpec

_PROVIDER_REGISTRY: dict[str, type[Provider]] = {}


# Bound to the concrete class so the decorator hands back that class, not ``type[Provider]``.
ProviderT = TypeVar("ProviderT", bound=type[Provider])

# Subpackages whose modules register the built-in providers on import.
_BUILTIN_PROVIDER_PACKAGES = ("extract", "layoutdet", "parse")


@functools.cache
def load_builtin_providers() -> None:
    """Import the built-in provider subpackages so their providers are registered.

    Deferred to first use: they import every provider SDK, which helpers that only
    need the evaluation or schema code should not pay for. Runs once: a provider whose
    SDK is missing raises ImportError each time it is imported, so a retry would
    repeat those failed imports on every create_provider call.
    """
    for package in _BUILTIN_PROVIDER_PACKAGES:
        importlib.import_module(f"parse_bench.inference.providers.{package}").load_providers()


def register_provider(provider_name: str) -> Callable[[ProviderT], ProviderT]:
    """
    Decorator to register a Provider class for a given vendor.

    Example:

        @register_provider("llama")
        class LlamaProvider(Provider):
            ...

    Then later:

        provider = create_provider(pipeline_spec)
    """

    def decorator(cls: ProviderT) -> ProviderT:
        if provider_name in _PROVIDER_REGISTRY:
            raise ValueError(f"Provider already registered for '{provider_name}'")
        _PROVIDER_REGISTRY[provider_name] = cls
        return cls

    return decorator


def create_provider(pipeline: PipelineSpec) -> Provider:
    """
    Instantiate a Provider for the given PipelineSpec.

    :param pipeline: PipelineSpec with provider, product_type, and config
    :return: Concrete Provider instance
    :raises ProviderConfigError: If provider is not registered
    """
    provider_name = pipeline.provider_name
    # Resolve exact parse module names without importing unrelated providers or SDKs.
    # Aliases and providers in other packages still use full discovery.
    if provider_name not in _PROVIDER_REGISTRY:
        from parse_bench.inference.providers.parse import load_provider

        try:
            load_provider(provider_name)
        except ImportError as exc:
            raise ProviderConfigError(f"Cannot load provider '{provider_name}': {exc}") from exc
    if provider_name not in _PROVIDER_REGISTRY:
        load_builtin_providers()
    provider_cls = _PROVIDER_REGISTRY.get(provider_name)
    if provider_cls is None:
        raise ProviderConfigError(f"No provider registered for '{provider_name}'")

    return provider_cls(
        provider_name=provider_name,
        base_config=pipeline.config,
    )
