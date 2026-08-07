<div align="center">
  <h1>NGD-SLAM: Towards Real-Time Dynamic SLAM<br>without GPU</h2>
  <b>IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS) 2025</b>
  <p>
    <a href="https://yuhaozhang7.github.io" target="_blank">Yuhao Zhang</a><sup>1,2</sup>,
    <a href="#" target="_blank">Mihai Bujanca</a><sup>3</sup>,
    <a href="#" target="_blank">Mikel Luján</a><sup>1</sup><br>
    <sup>1</sup>University of Manchester &nbsp;
    <sup>2</sup>University of Cambridge &nbsp;
    <sup>3</sup>Qualcomm XR Labs
  </p>

  [<img src="https://img.shields.io/badge/%E2%80%8BarXiv--b31b1b?style=social&logo=arxiv" alt="arXiv">](https://arxiv.org/abs/2405.07392)
  [<img src="https://img.shields.io/badge/IEEE%20Xplore--00629B?style=social&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgOC40NSA3LjEgNy4xIj48Y2xpcFBhdGggaWQ9ImMiPjxwYXRoIGQ9Ik0zLjU1IDguNDUgNy4xIDEyIDMuNTUgMTUuNTUgMCAxMnoiLz48L2NsaXBQYXRoPjxnIGNsaXAtcGF0aD0idXJsKCNjKSI+PHBhdGggZmlsbD0iIzAwNjI5QiIgZD0iTTMuMzUgMTIuNjFjLS4wMi4zNzQtLjAyNS43Mi0uMDUyIDEuMDk2Yy4xNDguMDEzLjMxNS4wMjYuNDczLjAwM2wtLjA0Ny0xLjA0NmwtLjAwOS0uMDVjLS4xMi4wMDUtLjIzNC4wMS0uMzY1LS4wMDN6TTIuNDI0IDExLjU1OWMtLjE4Mi4wOTEtLjQ1LjIzLS40MjEuNDhjLjA0LjEzNi4xODcuMjI0LjMwNC4yOGMuNjQ3LjI4NiAxLjUwNi4yOTUgMi4xOS4wODNjLjE2OC0uMDY1LjM5NS0uMTYuNDI2LS4zNjZjLS4wMDItLjE3MS0uMTgzLS4yNzktLjMxMy0uMzQ0di0uMDA4YS41NzUuNTc1IDAgMCAxIC4xNDQtLjAzOXYtLjAwNGMtLjIyOC0uMDQxLS40NS0uMTAxLS42NzEtLjE2Yy4wNDMuMDk3LjA3My4yLjEwOS4zMDFjLjA2Ny0uMDIxLjEzNS0uMDM4LjIwNy0uMDQ3Yy4xMTcuMDQ1LjI4NC4xMS4zLjI1NmMuMDE0LjEzNy0uMTM2LjIwNC0uMjMuMjZjLS41MDEuMTgxLTEuMDY1LjItMS41ODguMDZjLS4xNDQtLjA0NS0uMzUzLS4xMDMtLjM3LS4yODdjLjEwMi0uMjQyLjM2Ny0uMjkyLjU4OC0uMzUxYy0uMTE0LS4wNzMtLjIzLS4xMzgtLjM0LS4yMmMtLjExOS4wMDctLjIyNy4wNTktLjMzNS4xMDZ6TTMuNTMxIDEwLjA5OWwtLjA2NC4yMDhsLS4zMjYuOTMyYy4wODIuMDA4LjE4MyAwIC4yNjMuMDA4di4wMDhsLS4wNDggMS4wNTRsLjAwOC4wMWMuMTA0LjAxLjIzNC4wMTYuMzQtLjAwMlYxMi4zbC0uMDQyLTEuMDIybC4wMDYtLjAzNWwuMjg2LS4wMDRhNDYuNzI3IDQ2LjcyNyAwIDAgMS0uNDE0LTEuMTR6TTMuMzgxIDkuNjNjLjIzOS0uMTYzLjQ1My4wNjUuNjM5LjE5NWMuNzE3LjU3OCAxLjM5MyAxLjIzOCAxLjkwOSAxLjk4NGMuMDY1LjA5Ni4wOTQuMjQ2LjAzNi4zNTVjLS4xMzQuMjIzLS4zMTQuNDI2LS40ODUuNjMzdi4wMTFjLS40MjYuNDU0LS44NzYuOTItMS4zNjMgMS4zMDVjLS4yMzcuMTQ0LS40NTUuNDYtLjc2MS4yNjRhMTEuMDA3IDExLjAwNyAwIDAgMS0xLjkyNy0xLjgyYy0uMDk2LS4xNDktLjI0Ni0uMjcxLS4zMTItLjQ0Yy0uMDkzLS4yMy4xMTItLjM5NC4yMjktLjU2NmMuNTc2LS43MSAxLjI5MS0xLjQwNyAyLjAzNC0xLjkyek0zLjk4MSA4Ljk1MmwtLjI2Ni0uMzc2Yy0uMDMyLS4wMi0uMDczLS4wNTItLjEwOC0uMDYyYy0uMDc5LS4wMzQtLjE2My4wMDctLjIyNy4wNTZsLS40OC42MjRjLS43NjkuOTUzLTEuNjggMS44NDMtMi42NzMgMi41MjVjLS4wNzkuMDYxLS4xOTUuMTIxLS4yMi4yMjJjLS4wMjYuMDkxLjAyMi4xNjYuMDc4LjIyM2ExMy4wNjEgMTMuMDYxIDAgMCAxIDIuMjM0IDEuOTRjLjEyLjEyNy4yMTcuMjUyLjMzNS4zN2MuMTk4LjI2NS40My41My42MTMuODEzYy4wNTcuMDYuMDY2LjE1OC4xNTYuMTg3Yy4wNy4wMjQuMTU2LjA0LjIyMyAwbC4wNjYtLjA2N2ExMy4yNjkgMTMuMjY5IDAgMCAxIDMuMDM0LTMuMDZjLjExNy0uMTAzLjM0LS4xNDIuMzQzLS4zMzZhLjMwOC4zMDggMCAwIDAtLjEzNy0uMjI2bC0uMDItLjAwM2MtLjYtLjQwOC0xLjE1OS0uODctMS42ODYtMS4zOTRsLS41ODItLjYwOWExNi41OTUgMTYuNTk1IDAgMCAxLS42ODQtLjgyN3pNNC4wMiA5LjYyNGMuMjA2LjE1Ny40Mi4zMzYuNjEuNTE4bC4wMzQuMDJhMTAuMTIyIDEwLjEyMiAwIDAgMSAxLjQwNSAxLjU5MmMuMDY1LjEuMTIyLjIxMi4wODYuMzQzYy0uMTMzLjMzMi0uNDAzLjU5Ny0uNjM5Ljg4N2MtLjUxLjU1LTEuMDUgMS4wODEtMS42NTIgMS41MDZjLS4xMjIuMDg2LS4yODcuMTY2LS40MzMuMDk3Yy0uNDQ0LS4yMzItLjgxOC0uNjEzLTEuMjA3LS45NmMtLjQ1LS40MTctLjkwMi0uOTA0LTEuMjQ0LTEuNDEzYS40MTcuNDE3IDAgMCAxLS4wNjQtLjI1M2MuMDQ0LS4xNzYuMTY1LS4zMi4yNzktLjQ2OWMuNDAzLS41MTQuODk3LTEuMDAyIDEuMzk3LTEuNDQ3Yy4wMTEtLjAxMi4wMzItLjAzNi4wNS0uMDQ3Yy4yMTUtLjE4Ni40MjgtLjM1LjY1Mi0uNTExYy4yMzQtLjE4Mi41MjktLjAzMS43MjYuMTM3eiIvPjwvZz48L3N2Zz4=" alt="IEEE Xplore">](https://ieeexplore.ieee.org/abstract/document/11246202)
  [<img src="https://img.shields.io/badge/Bilibili--red?style=social&logo=bilibili" alt="Bilibili">](https://www.bilibili.com/video/BV1XKT5eaEsT/)
</div>

<p align="center">
  <img src="assets/bonn_crowd_small.gif" alt="GIF 1" width="35%">
  &nbsp;&nbsp;
  <img src="assets/bonn_mov_small.gif" alt="GIF 2" width="35%">
</p>

This is a visual SLAM system designed for dynamic environments, based on the [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) framework. It runs in real-time on a single laptop CPU without compromising tracking accuracy.


# 1. Prerequisites
The system is tested on **Ubuntu 20.04** and **22.04**, and it should be easy to compile in other platforms. A powerful computer will provide more stable and accurate results.

## C++11 or C++0x Compiler
It uses the new thread and chrono functionalities of C++11.

## Pangolin
It uses [Pangolin](https://github.com/stevenlovegrove/Pangolin) for visualization and user interface. Dowload and install instructions can be found at: https://github.com/stevenlovegrove/Pangolin.

## OpenCV
It uses [OpenCV](http://opencv.org) to manipulate images and features. Dowload and install instructions can be found at: http://opencv.org. **Required at leat 4.4**.

## Eigen3
Required by g2o (see below). Download and install instructions can be found at: http://eigen.tuxfamily.org. **Required at least 3.1.0**.

## YOLO (Included in Thirdparty folder)
It uses the [C++ version](https://github.com/hpc203/yolov34-cpp-opencv-dnn) of the [YOLO-fastest](https://github.com/dog-qiuqiu/Yolo-Fastest.git) model. The model configuration and pre-trained weights are included in the *Thirdparty* folder and are loaded using OpenCV.

## DBoW2 and g2o (Included in Thirdparty folder)
It uses modified versions of the [DBoW2](https://github.com/dorian3d/DBoW2) library to perform place recognition and [g2o](https://github.com/RainerKuemmerle/g2o) library to perform non-linear optimizations. Both modified libraries (which are BSD) are included in the *Thirdparty* folder.

## Python
Required to calculate the alignment of the trajectory with the ground truth. **Required Numpy module**.

* (win) http://www.python.org/downloads/windows
* (deb) `sudo apt install libpython2.7-dev`
* (mac) preinstalled with osx

# 2. Building NGD-SLAM
Clone the repository:
```
git clone https://github.com/yuhaozhang7/NGD-SLAM.git NGD-SLAM
```

It provides a script `build.sh` to build the libraries. Please make sure you have installed all required dependencies. Execute:
```
cd NGD-SLAM
chmod +x build.sh
./build.sh
```

# 3. Running TUM Examples
[TUM dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) includes sequences that are captured using an RGB-D camera in dynamic environments. Download the desired sequence and uncompress it. Below is an example command for the *freiburg3_walking_xyz* sequence:
```
./Examples/RGB-D/rgbd_tum ./Vocabulary/ORBvoc.txt ./Examples/RGB-D/TUM3.yaml ./path/to/TUM/rgbd_dataset_freiburg3_walking_xyz ./Examples/RGB-D/associations/fr3_walk_xyz.txt
```

# 4. Citation
If you find this work to be useful in your research, please consider citing:
```bibtex
@inproceedings{zhang2025ngdslam,
  title={{NGD-SLAM}: Towards Real-Time Dynamic SLAM without GPU},
  author={Zhang, Yuhao and Bujanca, Mihai and Luján, Mikel},
  booktitle={IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={3467--3473},
  year={2025},
  doi={10.1109/IROS60139.2025.11246202},
  publisher={IEEE}
}
```
