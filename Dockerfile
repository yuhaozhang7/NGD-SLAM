# NGD-SLAM (IROS 2025) -- RGB-D SLAM for dynamic scenes, CPU only, headless.
#
# Build (2 parallel jobs; -march=native in the CMake files ties the image to the build machine's CPU type):
#   docker build --progress=plain -t ngdslam:demo .
#
# Data (TUM RGB-D fr3 walking_{xyz,rpy,halfsphere,static}, about 2 GB of downloads, public):
#   bash docker/get_tum.sh <data>            # one sequence only: bash docker/get_tum.sh <data> xyz
#
# Demo: one run of each sequence (about 3 minutes), ATE/RPE against the ground truth and Table I of the paper:
#   docker run --rm -v <data>:/data:ro ngdslam:demo
# It prints every criterion. The exit code only tells if walking_xyz and walking_static are complete and in real time.
# Options (environment): RUNS (1; we used 5), SEQS ("xyz rpy half static"), STRICT=1 (the exit code asks for all
# criteria), MAX_FRAMES (0 = all), OUT_DIR (default: a new temporary directory; mount a writable folder there to keep
# the trajectories).
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates curl \
        libopencv-dev libeigen3-dev libboost-serialization-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglew-dev libgl1-mesa-dev libegl1-mesa-dev libwayland-dev libxkbcommon-dev \
        wayland-protocols libepoxy-dev python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Pangolin is linked by the library even when its viewer is not started
RUN git clone --depth 1 -b v0.8 https://github.com/stevenlovegrove/Pangolin.git /tmp/Pangolin \
    && cmake -S /tmp/Pangolin -B /tmp/Pangolin/build -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF \
    && cmake --build /tmp/Pangolin/build -j2 && cmake --install /tmp/Pangolin/build \
    && rm -rf /tmp/Pangolin && ldconfig

RUN pip3 install "numpy==1.26.4" "scipy==1.11.4" "matplotlib==3.8.4" "pandas==2.1.4" "evo==1.28.0"

WORKDIR /opt/ngd
COPY CMakeLists.txt ./
COPY include include
COPY src src
COPY Thirdparty Thirdparty
COPY Examples Examples
COPY Examples_old Examples_old
COPY Vocabulary Vocabulary
COPY evaluation evaluation

# The steps of build.sh with 2 jobs; the headless program is rgbd_tum.cc with the viewer flag off.
# g2o is built inside the main project (as upstream's full "make" also does), so that it gets the same -std=c++14:
# built alone, GCC 11 uses C++17, where Eigen's aligned new/delete differ, and the program aborts in frame 2.
RUN tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary \
    && cmake -S Thirdparty/DBoW2 -B Thirdparty/DBoW2/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build Thirdparty/DBoW2/build -j2 \
    && sed -i 's/ORB_SLAM3::System::RGBD,true)/ORB_SLAM3::System::RGBD,false)/' Examples/RGB-D/rgbd_tum.cc \
    && grep -q 'System::RGBD,false)' Examples/RGB-D/rgbd_tum.cc \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j2 --target g2o \
    && cmake --build build -j2 --target rgbd_tum \
    && rm -rf /opt/ngd/build

COPY docker docker
RUN useradd -m -u 1000 slam
USER slam
CMD ["bash", "/opt/ngd/docker/run_demo.sh"]
