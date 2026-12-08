import os


class OneapiUnavailableError(RuntimeError):
    pass


def _requested_jax_platform() -> str | None:
    platforms = os.environ.get('JAX_PLATFORMS')
    if platforms is None:
        import sys

        jax = sys.modules.get('jax')
        platforms = getattr(getattr(jax, 'config', None), 'jax_platforms', None)
    if not platforms:
        return None
    return platforms.split(',')[0].strip().lower()


def _oneapi_plugin_installed() -> bool:
    from importlib.util import find_spec

    if find_spec('jax_plugins') is None:
        return False
    return any(find_spec(name) is not None for name in ('jax_plugins.xla_oneapi', 'jax_plugins.oneapi'))


def _local_devices(backend: str | None=None) -> tuple:
    import jax

    return tuple(jax.local_devices(backend=backend))


def _oneapi_devices() -> tuple:
    requested_platform = _requested_jax_platform()
    if requested_platform and requested_platform not in ('oneapi', 'gpu'):
        return ()
    if not _oneapi_plugin_installed():
        if requested_platform == 'oneapi':
            raise OneapiUnavailableError('oneAPI was requested, but its JAX plugin is not installed; reinstall with bash install.sh oneapi')
        return ()
    try:
        oneapi_devices = _local_devices('oneapi')
    except RuntimeError:
        oneapi_devices = ()
    try:
        active_devices = _local_devices()
    except RuntimeError as failure:
        if requested_platform == 'oneapi' or requested_platform is None:
            raise _unavailable_oneapi_error() from failure
        return ()
    if active_devices and oneapi_devices and len(active_devices) == len(oneapi_devices) and all(
        device in active_devices for device in oneapi_devices
    ):
        return oneapi_devices
    if requested_platform == 'oneapi' or (
        requested_platform is None
        and (not active_devices or all(device.platform == 'cpu' for device in active_devices))
    ):
        raise _unavailable_oneapi_error()
    return ()


def _unavailable_oneapi_error() -> OneapiUnavailableError:
    import sys

    return OneapiUnavailableError(
        f'JAX did not initialize the installed oneAPI plugin; check Intel GPU access and add {sys.prefix}/lib to LD_LIBRARY_PATH'
    )


def _disable_oneapi_compilation_cache() -> None:
    import jax

    jax.config.update('jax_compilation_cache_dir', None)
    if jax.config.jax_enable_compilation_cache:
        jax.config.update('jax_enable_compilation_cache', False)


def _oneapi_compiler_options() -> dict[str, str] | None:
    if _oneapi_devices():
        return {'xla_gpu_enable_command_buffer': ''}
    return None
