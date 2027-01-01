// Finds masks that deserve a second look, and frames whose picture is no longer the one a mask was made from.
#pragma once
#include <QMap>
#include "core/Model.h"

namespace roto {

// Frames of an object that look wrong, each with the reason in plain words. Frames the user has
// selected by hand are trusted. `disputed` holds masks another engine disagreed with; an entry
// counts only while that very mask is still in use.
QMap<int, QString> checkMasks(const Layer& l, const QMap<int, MaskPtr>& disputed = {});

bool masksDisagree(const cv::Mat& a, const cv::Mat& b);

// A small copy of a frame that survives re-encoding, to tell later whether the frame has changed.
QByteArray pictureOf(const cv::Mat& rgba);
bool samePicture(const QByteArray& a, const QByteArray& b);
}  // namespace roto
