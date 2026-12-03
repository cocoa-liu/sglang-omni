#!/usr/bin/env python3
"""Validate and package the complete CANN 9.2 A2 kernel release."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from typing import TypedDict

KERNEL_VERSION = "2026.11.0.post18"
KERNEL_REVISION = "ae205b2e3a7db2358089bd391eed1c034fb922c7"
PACKAGE_NAME = (
    f"sgl-kernel-npu-{KERNEL_VERSION}-torch2.13.0-py312-cann9.2.0-910b-aarch64.zip"
)
DISTRIBUTIONS = {"sgl-kernel-npu", "deep-ep", "attentions", "torch-memory-saver"}
THIRD_PARTY_REVISIONS = {
    "sgl_ops_transformer": ("d2f3da154d26a02e220dbd224f74dd1e5368b925", 8),
    "sgl_ops_transformer_experimental": (
        "53f5c56996be158b52579d9cdd484b54a38dfb64",
        2,
    ),
    "sgl_ops_transformer_dsv4": ("3baf8ac0eba25fa464260a43bab8d5bac1fefb8a", 5),
}


class VendorManifest(TypedDict):
    name: str
    commit: str
    cann_version: str
    arch_version: str
    soc: str
    ops: list[str]
    vendor_directory: str
    files: dict[str, str]


class BuildManifest(TypedDict):
    selection_kind: str
    arch_version: str
    compute_units: list[str]
    operators_by_type: dict[str, list[str]]
    third_party: list[VendorManifest]


class WheelMetadata(TypedDict):
    name: str
    version: str
    filename: str
    sha256: str
    size_bytes: int


def validate_manifest(archive: zipfile.ZipFile, kernel_source: Path) -> None:
    manifest: BuildManifest = json.loads(
        archive.read("sgl_kernel_npu/_build_manifest.json")
    )
    if (
        manifest["selection_kind"] != "all"
        or manifest["arch_version"] != "2201"
        or "ascend910b" not in manifest["compute_units"]
    ):
        raise ValueError("Expected the complete architecture 2201 kernel wheel")
    else:
        pass
    selected_operators = (
        archive.read("sgl_kernel_npu/_cann/selected-operators.txt")
        .decode()
        .splitlines()
    )
    if set(selected_operators) != set(manifest["operators_by_type"]["cann"]):
        raise ValueError("Native operator selection differs from the manifest")
    else:
        pass
    vendors = manifest["third_party"]
    if len(vendors) != len(THIRD_PARTY_REVISIONS) or {
        vendor["name"] for vendor in vendors
    } != set(THIRD_PARTY_REVISIONS):
        raise ValueError("The wheel must contain all three third-party vendors")
    else:
        pass
    expected_operators: dict[str, list[str]] = {}
    for profile_path in sorted(
        (kernel_source / "third_party/profiles/cann-9.2.0").glob("*.json")
    ):
        profile = json.loads(profile_path.read_text())
        for configuration in [profile, *profile.get("additional_builds", [])]:
            expected_operators[configuration["name"]] = configuration["ops"]["arch22"]
    for vendor in vendors:
        revision, operator_count = THIRD_PARTY_REVISIONS[vendor["name"]]
        if (
            vendor["commit"] != revision
            or vendor["cann_version"] != "9.2.0"
            or vendor["arch_version"] != "2201"
            or vendor["soc"] != "ascend910b"
            or len(vendor["ops"]) != operator_count
            or set(vendor["ops"]) != set(expected_operators[vendor["name"]])
        ):
            raise ValueError(f"Unexpected A2 vendor configuration: {vendor['name']}")
        else:
            pass
        directory = vendor["vendor_directory"]
        if PurePosixPath(directory).name != directory or directory in (".", ".."):
            raise ValueError(f"Invalid vendor directory: {directory}")
        else:
            pass
        prefix = f"sgl_kernel_npu/_cann/vendors/{directory}/"
        archive_files = {
            filename.removeprefix(prefix)
            for filename in archive.namelist()
            if filename.startswith(prefix) and not filename.endswith("/")
        }
        if archive_files != set(vendor["files"]):
            raise ValueError(f"Vendor file inventory differs: {vendor['name']}")
        else:
            pass
        for filename, expected_sha256 in vendor["files"].items():
            actual_sha256 = hashlib.sha256(archive.read(prefix + filename)).hexdigest()
            if actual_sha256 != expected_sha256:
                raise ValueError(f"Vendor checksum mismatch: {prefix}{filename}")
            else:
                pass
        license_path = f"sgl_kernel_npu/_third_party/licenses/{vendor['name']}/LICENSE"
        if not archive.read(license_path):
            raise ValueError(f"Empty third-party license: {license_path}")
        else:
            pass
    for filename in (
        "sgl_kernel_npu/lib/libsgl_kernel_npu.so",
        "sgl_kernel_npu/_cann/vendors/sgl_kernel_npu/op_api/lib/libcust_opapi.so",
    ):
        if not archive.getinfo(filename).file_size:
            raise ValueError(f"Empty native library: {filename}")
        else:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel_source", type=Path)
    parser.add_argument("output_directory", type=Path)
    arguments = parser.parse_args()
    kernel_source = arguments.kernel_source.resolve()
    output_directory = arguments.output_directory.resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(kernel_source), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        revision != KERNEL_REVISION
        or os.environ["KERNEL_REVISION"] != revision
        or os.environ["KERNEL_VERSION"] != KERNEL_VERSION
    ):
        raise ValueError("Kernel source does not match the fixed release revision")
    else:
        pass
    base_image = os.environ["CANN_IMAGE"]
    if not re.fullmatch(r".+@sha256:[0-9a-f]{64}", base_image):
        raise ValueError("CANN_IMAGE must include its immutable SHA256 digest")
    else:
        pass
    torch_version = subprocess.check_output(
        [sys.executable, "-c", "import torch; print(torch.__version__)"],
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        text=True,
    ).strip()
    torch_npu_version = importlib.metadata.version("torch-npu")
    if (
        torch_version.split("+", 1)[0] != "2.13.0"
        or torch_npu_version.split("+", 1)[0] != "2.13.0"
        or sys.version_info[:2] != (3, 12)
    ):
        raise ValueError("Expected Python 3.12, Torch 2.13.0 and torch-npu 2.13.0")
    else:
        pass
    wheel_paths = sorted((kernel_source / "output").glob("*.whl"))
    if len(wheel_paths) != len(DISTRIBUTIONS):
        raise ValueError("Expected exactly four output wheels")
    else:
        pass
    wheels: dict[str, WheelMetadata] = {}
    licenses = {
        "LICENSES/sgl-kernel-npu/LICENSE": (kernel_source / "LICENSE").read_bytes(),
        "LICENSES/attentions/NOTICE": (
            kernel_source / "python/attentions/attentions/__init__.py"
        )
        .read_bytes()
        .split(b"\n\n", 1)[0]
        + b"\n",
    }
    for wheel_path in wheel_paths:
        with zipfile.ZipFile(wheel_path) as archive:
            metadata_paths = [
                filename
                for filename in archive.namelist()
                if filename.endswith(".dist-info/METADATA")
            ]
            if (
                len(metadata_paths) != 1
                or not wheel_path.name.endswith("-cp312-cp312-linux_aarch64.whl")
                or archive.testzip() is not None
            ):
                raise ValueError(f"Invalid ARM64 Python 3.12 wheel: {wheel_path.name}")
            else:
                pass
            metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
            distribution = re.sub(r"[-_.]+", "-", metadata["Name"]).lower()
            if distribution not in DISTRIBUTIONS or distribution in wheels:
                raise ValueError(
                    f"Unexpected or duplicate distribution: {distribution}"
                )
            elif distribution == "sgl-kernel-npu":
                validate_manifest(archive, kernel_source)
            else:
                pass
            for filename in archive.namelist():
                if not filename.endswith("/") and PurePosixPath(
                    filename
                ).name.upper().startswith(("LICENSE", "NOTICE", "COPYING")):
                    licenses[f"LICENSES/{distribution}/{filename}"] = archive.read(
                        filename
                    )
                else:
                    pass
            wheels[distribution] = {
                "name": metadata["Name"],
                "version": metadata["Version"],
                "filename": wheel_path.name,
                "sha256": hashlib.sha256(wheel_path.read_bytes()).hexdigest(),
                "size_bytes": wheel_path.stat().st_size,
            }
    source_patch = subprocess.check_output(
        ["git", "-C", str(kernel_source), "diff", "--binary"]
    )
    if not source_patch:
        raise ValueError("Expected the recorded A2 source patch")
    else:
        pass
    build_metadata = {
        "kernel_version": KERNEL_VERSION,
        "kernel_revision": revision,
        "base_image": base_image,
        "source_patch": "a2-source.patch",
        "source_patch_sha256": hashlib.sha256(source_patch).hexdigest(),
        "python_version": sys.version,
        "torch_version": torch_version,
        "torch_npu_version": torch_npu_version,
        "wheels": wheels,
        "validation": "Archive integrity and vendor checksums; no NPU execution",
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    metadata_path = output_directory / "build-metadata.json"
    metadata_path.write_text(
        json.dumps(build_metadata, indent=2, sort_keys=True) + "\n"
    )
    patch_path = output_directory / "a2-source.patch"
    patch_path.write_bytes(source_patch)
    archive_path = output_directory / PACKAGE_NAME
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for wheel_path in wheel_paths:
            archive.write(wheel_path, wheel_path.name)
        archive.write(metadata_path, metadata_path.name)
        archive.write(patch_path, patch_path.name)
        for filename, license_text in sorted(licenses.items()):
            archive.writestr(filename, license_text)
    checksums = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in (archive_path, metadata_path, patch_path)
    )
    (output_directory / "SHA256SUMS").write_text(checksums)
    print(
        f"Validated and packaged {archive_path} ({archive_path.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    main()
else:
    pass
