/// @brief 实现程序状态码到稳定协议字符串的映射。
#include "scw/model/diagnostics.h"

namespace scw {

const char* ToStableStatusCode(StatusCode code) {
    switch (code) {
        case StatusCode::Ok:
            return "ok";
        case StatusCode::InvalidInput:
            return "invalid_input";
        case StatusCode::EmptyMesh:
            return "empty_mesh";
        case StatusCode::IoError:
            return "io_error";
        case StatusCode::TopologyFailure:
            return "topology_failure";
        case StatusCode::SelfIntersectionResidual:
            return "self_intersection_residual";
        case StatusCode::LeakDetected:
            return "leak_detected";
        case StatusCode::InternalError:
            return "internal_error";
    }
    return "internal_error";
}

}  // 命名空间 scw
