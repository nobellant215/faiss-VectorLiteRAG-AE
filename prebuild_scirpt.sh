#!/bin/bash

BUILD=build

RESET=$1

if [[ "$RESET" == "r" ]]; then
	rm -rf ${BUILD}
	echo "cleared ${BUILD}"
fi

if [[ -d "${BUILD}" ]]; then
    echo "build folder already exists. Skipping CMake configuration."
else
    echo "build folder does not exist. Running CMake configuration..."
    cmake -B ${BUILD} \
	-DCMAKE_BUILD_TYPE=Debug \
	-DFAISS_ENABLE_GPU=ON \
	-DFAISS_ENABLE_CUVS=OFF \
	-DFAISS_ENABLE_PYTHON=ON \
	-DFAISS_ENABLE_CACHEFLOW=ON \
	-DFAISS_OPT_LEVEL=avx2 \
	-DBLA_VENDOR=Intel10_64_dyn;
fi
