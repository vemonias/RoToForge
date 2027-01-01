// Reads and writes .rotoforge files: compressed JSON followed by PNG-encoded masks.
#pragma once
#include <QJsonObject>
#include "core/Model.h"

namespace roto {
struct ProjectFile {
    // Written to a temporary file and renamed, so a crash or full disk never damages the old file.
    static bool save(const Project& p, const QString& path, QString* error);
    static bool load(const QString& path, Project& out, QString* error);
    static constexpr const char* kExtension = "rotoforge";
};
}  // namespace roto
