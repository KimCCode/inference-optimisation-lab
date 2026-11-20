
import platform

from inference_lab.environment import EnvironmentCollector


def test_collect_returns_expected_fields():
    result = EnvironmentCollector().collect()

    assert result["python_version"] == platform.python_version()
    assert result["platform"] == platform.system()
    assert "gpu" in result
    assert "packages" in result
    assert "cuda_version" in result


def test_package_versions():
    result = EnvironmentCollector().collect()

    assert "torch" in result["packages"]
    assert "vllm" in result["packages"]

    for version in result["packages"].values():
        assert version is None or isinstance(version, str)


def test_gpu_info_structure():
    result = EnvironmentCollector._get_gpu_info()

    if result is None:
        return

    assert "devices" in result

    for device in result["devices"]:
        assert isinstance(device["index"], int)
        assert isinstance(device["name"], str)
        assert isinstance(device["memory_bytes"], int)
        assert isinstance(device["compute_capability"], str)


def test_cuda_version_type():
    result = EnvironmentCollector._get_cuda_version()

    assert result is None or isinstance(result, str)
