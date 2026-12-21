/// @brief 可选独立进程动态链接 OpenCASCADE STEP 离散命令行工具（与 MIT 核心库严格进程隔离）。
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <BRepMesh_IncrementalMesh.hxx>
#include <BRep_Tool.hxx>
#include <Poly_Triangulation.hxx>
#include <STEPControl_Reader.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Shape.hxx>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "用法: scw_step_tess <input.stp> <output.stl> <output.fids> [linear_deflection]\n";
        return 1;
    }
    const std::string in_step = argv[1];
    const std::string out_stl = argv[2];
    const std::string out_fids = argv[3];
    const double lin_defl = (argc >= 5) ? std::stod(argv[4]) : 0.2;

    STEPControl_Reader reader;
    if (reader.ReadFile(in_step.c_str()) != IFSelect_RetDone) {
        std::cerr << "错误：无法读取 STEP 文件 " << in_step << "\n";
        return 2;
    }
    reader.TransferRoots();
    const TopoDS_Shape shape = reader.OneShape();
    if (shape.IsNull()) {
        std::cerr << "错误：STEP 转换结果为空几何体。\n";
        return 3;
    }

    BRepMesh_IncrementalMesh mesher(shape, lin_defl, Standard_False, 0.5, Standard_True);
    mesher.Perform();

    struct RawTri {
        float p[9];
        int32_t face_id;
    };
    std::vector<RawTri> tris;
    int32_t face_idx = 0;

    for (TopExp_Explorer exp(shape, TopAbs_FACE); exp.More(); exp.Next(), ++face_idx) {
        const TopoDS_Face& face = TopoDS::Face(exp.Current());
        TopLoc_Location loc;
        Handle(Poly_Triangulation) poly = BRep_Tool::Triangulation(face, loc);
        if (poly.IsNull()) continue;
        const gp_Trsf trsf = loc.Transformation();
        const bool reversed = (face.Orientation() == TopAbs_REVERSED);
        for (int i = 1; i <= poly->NbTriangles(); ++i) {
            int n1 = 0, n2 = 0, n3 = 0;
            poly->Triangle(i).Get(n1, n2, n3);
            if (reversed) std::swap(n2, n3);
            const gp_Pnt q1 = poly->Node(n1).Transformed(trsf);
            const gp_Pnt q2 = poly->Node(n2).Transformed(trsf);
            const gp_Pnt q3 = poly->Node(n3).Transformed(trsf);
            RawTri rt;
            rt.p[0] = static_cast<float>(q1.X());
            rt.p[1] = static_cast<float>(q1.Y());
            rt.p[2] = static_cast<float>(q1.Z());
            rt.p[3] = static_cast<float>(q2.X());
            rt.p[4] = static_cast<float>(q2.Y());
            rt.p[5] = static_cast<float>(q2.Z());
            rt.p[6] = static_cast<float>(q3.X());
            rt.p[7] = static_cast<float>(q3.Y());
            rt.p[8] = static_cast<float>(q3.Z());
            rt.face_id = face_idx;
            tris.push_back(rt);
        }
    }

    std::ofstream stl_out(out_stl, std::ios::binary);
    std::ofstream fid_out(out_fids);
    if (!stl_out || !fid_out) {
        std::cerr << "错误：无法创建输出 STL 或 .fids 文件。\n";
        return 4;
    }

    char hdr[80] = {};
    std::memcpy(hdr, "scw_step_tess isolated OCCT output", 34);
    stl_out.write(hdr, 80);
    const uint32_t tri_cnt = static_cast<uint32_t>(tris.size());
    stl_out.write(reinterpret_cast<const char*>(&tri_cnt), sizeof(uint32_t));
    const float zero_n[3] = {0.0f, 0.0f, 0.0f};
    const uint16_t attr = 0;
    for (const auto& rt : tris) {
        stl_out.write(reinterpret_cast<const char*>(zero_n), 12);
        stl_out.write(reinterpret_cast<const char*>(rt.p), 36);
        stl_out.write(reinterpret_cast<const char*>(&attr), 2);
        fid_out << rt.face_id << '\n';
    }

    std::cout << "{\"step_faces\":" << face_idx << ",\"tris\":" << tris.size() << "}\n" << std::flush;
    std::fflush(stdout);
    return 0;
}
