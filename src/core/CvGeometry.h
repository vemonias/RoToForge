#pragma once
// OpenCV 5 moved contour, homography, corner and distance declarations to new modules.
#include <opencv2/core.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/features.hpp>
#include <opencv2/geometry.hpp>
#else
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#endif
