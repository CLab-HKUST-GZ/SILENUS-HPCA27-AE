from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="silenus-index",
    version="1.0",
    ext_modules=[
        CUDAExtension(
            name=name,
            sources=["convert_indexes.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
        for name in ("custom_index_compiler", "custom_index_compiler_qwen3vl")
    ],
    cmdclass={"build_ext": BuildExtension},
)
