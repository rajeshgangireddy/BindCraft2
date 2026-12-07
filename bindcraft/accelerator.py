def _oneapi_plugin_installed() -> bool:
    from importlib.util import find_spec

    if find_spec('jax_plugins') is None:
        return False
    return any(find_spec(name) is not None for name in ('jax_plugins.xla_oneapi', 'jax_plugins.oneapi'))


def _local_devices(backend: str | None=None) -> tuple:
    import jax

    return tuple(jax.local_devices(backend=backend))


def _oneapi_devices() -> tuple:
    if not _oneapi_plugin_installed():
        return ()
    try:
        oneapi_devices = _local_devices('oneapi')
    except RuntimeError:
        oneapi_devices = ()
    if oneapi_devices:
        return oneapi_devices
    devices = _local_devices()
    if not devices or all(device.platform == 'cpu' for device in devices):
        import sys

        raise RuntimeError(f'JAX did not initialize the installed oneAPI plugin; check Intel GPU access and add {sys.prefix}/lib to LD_LIBRARY_PATH')
    return ()


def _disable_oneapi_compilation_cache() -> None:
    import jax

    if jax.config.jax_enable_compilation_cache:
        jax.config.update('jax_enable_compilation_cache', False)


def _oneapi_compiler_options() -> dict[str, str] | None:
    if _oneapi_devices():
        return {'xla_gpu_enable_command_buffer': ''}
    return None
