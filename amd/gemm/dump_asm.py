import argparse
import shutil
from pathlib import Path

import torch
from triton import knobs

from bench import DEVICE, load_kernel, name_to_torch_type


def dump_assembly(source, output_dir, dtype, m, n, k):
    matmul, stem = load_kernel(source)
    torch_dtype = name_to_torch_type[dtype]
    a = torch.zeros((m, k), device=DEVICE, dtype=torch_dtype)
    b = torch.zeros((n, k), device=DEVICE, dtype=torch_dtype).T
    artifacts = {}

    def collect_assembly(*, metadata, metadata_group, **kwargs):
        for name, path in metadata_group.items():
            if name.endswith(".amdgcn"):
                # Include the specialization so autotuned variants keep distinct files.
                filename = f"{stem}.{dtype}.{m}x{n}x{k}.{Path(name).stem}.{metadata['hash'][:12]}.s"
                artifacts[filename] = path

    with knobs.compilation.scope():
        knobs.compilation.listener = collect_assembly
        knobs.compilation.store_binary_only = False
        knobs.compilation.always_compile = True
        matmul(a, b)
        torch.cuda.synchronize(DEVICE)

    if not artifacts:
        raise RuntimeError(f"{source}: matmul(a, b) produced no Triton AMD assembly")

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, path in artifacts.items():
        destination = output_dir / filename
        shutil.copyfile(path, destination)
        print(destination)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Example: python dump_asm.py 01_naive.py --dtype bf16 --K 4096",
    )
    parser.add_argument("files", nargs="+", type=Path, help="Kernel files defining matmul(a, b)")
    parser.add_argument("--dtype", choices=name_to_torch_type, default="fp16")
    parser.add_argument("--M", type=int, default=4096)
    parser.add_argument("--N", type=int, default=4096)
    parser.add_argument("--K", type=int, default=4096)
    parser.add_argument("--out-dir", type=Path, help="Output directory (default: beside each kernel file)")
    args = parser.parse_args()
    if min(args.M, args.N, args.K) < 1:
        parser.error("M, N, and K must be positive")

    for file in args.files:
        source = file.expanduser().resolve().with_suffix(".py")
        if not source.is_file():
            parser.error(f"Kernel file not found: {source}")
        dump_assembly(source, args.out_dir or source.parent, args.dtype, args.M, args.N, args.K)


if __name__ == "__main__":
    main()
