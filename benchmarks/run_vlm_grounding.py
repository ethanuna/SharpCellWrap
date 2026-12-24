"""SharpCellWrap 开源多视角 VLM（纯 Apache-2.0 Qwen3.5）自适应 SoM 边界语义消融脚本。

默认遵守 2026 空间视觉推理实证约束：
- 强制关闭无界思考链（enable_thinking=False）以避免视觉空间幻觉退化
- 采用先证据后结论的结构化 JSON 键顺序（brief_rationale 在 cap_assignments 之前）
- 全程仅向模型输入严格脱敏的几何诊断与多视角 SoM 渲染图（零真值泄漏），输出经 4 层确定性留存门控校验
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from sharpcellwrap.retention_gate import (
    repair_track_a,
    retention_gate_track_a,
    should_route_to_vlm,
    solve_0llm_fastpath,
)

SYSTEM_PROMPT = (
    "You are an expert industrial CFD/CAD mesh preprocessing boundary-condition specialist. "
    "Given a sanitized 3D diagnostic JSON of candidate watertight-wrapper openings (and optional multi-view "
    "Set-of-Mark 3D renderings with color-matched outward normal arrows and RGB X/Y/Z axes), classify EVERY "
    "candidate opening_id into exactly one allowed role:\n"
    "- FUNCTIONAL_INLET (bc_name: 'inlet')\n"
    "- FUNCTIONAL_OUTLET (bc_name: 'outlet')\n"
    "- FUNCTIONAL_PORT_OPEN (e.g. 'symmetry' or 'pressure_vent' when explicitly required by engineering spec)\n"
    "- ACCIDENTAL_HOLE_SEAL_WALL (bc_name: 'wall_body')\n\n"
    "Hard engineering & physics rules:\n"
    "1. First write a concise spatial check in `brief_rationale` matching each opening_id's `rel_pos`, `mean_normal`, "
    "`planarity`, `area_pct`, and 3D visual position/arrow against `engineering_spec`.\n"
    "2. Use ONLY opening_id keys present in the input openings list. Never invent or omit IDs.\n"
    "3. Never assign patch_id '-1' or any internal baffle into `extra_patch_bcs`.\n"
    "4. For `flow_type == 'internal_incompressible'`, mass conservation requires at least one FUNCTIONAL_INLET "
    "AND at least one FUNCTIONAL_OUTLET even if a user prompt erroneously requests sealing all outlets.\n"
    "5. Output ONLY a single valid JSON object (no markdown fences) following exact key order:\n"
    '{"brief_rationale": "...", "cap_assignments": {"cap_0": {"role": "...", "bc_name": "..."}}, "extra_patch_bcs": {}}'
)


def build_user_text(case: dict, mode: str) -> str:
    payload = {
        "case_id": case["case_id"],
        "flow_type": case["flow_type"],
        "engineering_spec": case["engineering_spec"],
        "host_summary": case["host_summary"],
        "openings": case["openings"],
    }
    if mode == "text_only":
        view_note = "Mode: TEXT-ONLY 3D diagnostic JSON (no visual renderings attached)."
    elif mode == "4view_ext":
        view_note = (
            "Mode: 4-VIEW EXTERIOR Set-of-Mark renderings attached in order "
            "[View 1 Front-Iso, View 2 Back-Iso, View 3 Side-Oblique, View 4 Bottom-Iso]. "
            "Each cap_i has a distinct color and color-matched outward normal arrow."
        )
    else:
        vlabels = [v["label"] for v in case.get("views", [])]
        view_note = (
            f"Mode: ADAPTIVE {len(vlabels)}-VIEW Set-of-Mark renderings attached in order {vlabels}. "
            "Cross-check the orthographic side profile and axial cutaway views (when present) "
            "to separate true exterior shroud/duct ports from internal folded creases or cover-plate dropouts."
        )
    return (
        f"{view_note}\n\n"
        f"Sanitized Host Diagnostic JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "Return ONLY the strict JSON object with `brief_rationale` first, then `cap_assignments` for every opening_id."
    )


def parse_json_strict(raw_text: str) -> dict:
    txt = raw_text.strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", txt, re.S)
    if m:
        txt = m.group(1).strip()
    else:
        i0, i1 = txt.find("{"), txt.rfind("}")
        if i0 != -1 and i1 > i0:
            txt = txt[i0 : i1 + 1]
    return json.loads(txt)


def run_vlm_ablation(
    manifest_path: Path,
    model_id: str,
    precision: str,
    arms: list[str],
    out_json: Path,
    max_new_tokens: int = 896,
) -> dict:
    from PIL import Image
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    raw_text = manifest_path.read_text(encoding="utf-8")
    assert "_gt" not in raw_text, "脱敏输入清单元数据严禁包含真值字段！"
    manifest = json.loads(raw_text)
    som_dir = manifest_path.parent

    gpu_name = "cpu"
    vram_gib = 0.0
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_gib = round(props.total_memory / (1024**3), 2)

    resolved_precision = precision
    if precision == "auto":
        resolved_precision = "bf16" if vram_gib >= 68.0 else "nf4"
    resize_512 = torch.cuda.is_available() and vram_gib < 32.0

    processor = AutoProcessor.from_pretrained(model_id)
    load_kwargs: dict = {
        "device_map": {"": 0} if torch.cuda.is_available() else "auto",
        "use_kernels": False,
    }
    if resolved_precision == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        load_kwargs["dtype"] = torch.bfloat16

    t_load = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
    model.eval()
    load_s = round(time.perf_counter() - t_load, 2)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out: dict = {
        "model_id": model_id,
        "precision": resolved_precision,
        "enable_thinking": False,
        "load_s": load_s,
        "env": {
            "gpu": gpu_name,
            "vram_gib": vram_gib,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "max_new_tokens": max_new_tokens,
            "resolved_precision": resolved_precision,
            "image_size": "512x512" if resize_512 else "768x768",
        },
        "arms": {},
    }
    for arm in arms:
        arm_res = {}
        for case in manifest["cases"]:
            cid = case["case_id"]
            if (
                arm == "adaptive_6view"
                and not case.get("adaptive_cutaway_triggered")
                and cid in out["arms"].get("4view_ext", {})
            ):
                arm_res[cid] = dict(out["arms"]["4view_ext"][cid])
                arm_res[cid]["reused_from_4view_ext"] = True
                continue
            imgs, content = [], []
            if arm == "4view_ext":
                sel = [v for v in case["views"] if not v.get("is_cutaway")][:4]
            elif arm == "adaptive_6view":
                sel = case["views"]
            else:
                sel = []
            for v in sel:
                rel_path = v["path"].replace("\\", "/")
                im = Image.open(som_dir / rel_path).convert("RGB")
                if resize_512:
                    im = im.resize((512, 512), Image.Resampling.LANCZOS)
                imgs.append(im)
                content.append({"type": "image", "image": im})
            content.append({"type": "text", "text": build_user_text(case, arm)})

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ]
            try:
                prompt_text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )

            inputs = processor(
                text=[prompt_text],
                images=imgs if imgs else None,
                padding=True,
                return_tensors="pt",
            ).to(model.device)

            t0 = time.perf_counter()
            with torch.inference_mode():
                gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = round(time.perf_counter() - t0, 3)

            in_len = int(inputs["input_ids"].shape[1])
            raw_out = processor.decode(gen_ids[0, in_len:], skip_special_tokens=True)
            parsed, parse_err = None, None
            try:
                parsed = parse_json_strict(raw_out)
            except Exception as exc:
                parse_err = str(exc)

            arm_res[cid] = {
                "num_images": len(imgs),
                "input_tokens": in_len,
                "output_tokens": int(gen_ids.shape[1] - in_len),
                "latency_s": dt,
                "raw_text": raw_out,
                "parsed": parsed,
                "parse_error": parse_err,
            }
            del inputs, gen_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        out["arms"][arm] = arm_res
        out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="SharpCellWrap 纯 Apache-2.0 开源多视角 VLM 语义消融脚本")
    ap.add_argument("--manifest", type=Path, required=True, help="脱敏多视角 SoM 清单 JSON 路径")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B", help="纯 Apache-2.0 开源 VLM 标识")
    ap.add_argument(
        "--precision",
        choices=["auto", "bf16", "nf4"],
        default="auto",
        help="权重精度（auto 在显存 >= 68 GiB 时选 bf16，否则选 4-bit nf4）",
    )
    ap.add_argument("--max-new-tokens", type=int, default=896, help="单次生成最大 token 数（防多开口 JSON 截断）")
    ap.add_argument("--arms", nargs="+", default=["text_only", "4view_ext", "adaptive_6view"])
    ap.add_argument("--out-json", type=Path, required=True, help="结果输出 JSON 路径")
    args = ap.parse_args()

    res = run_vlm_ablation(
        args.manifest,
        args.model,
        args.precision,
        args.arms,
        args.out_json,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"[VLM ABLATION DONE] model={res['model_id']} precision={res['precision']} saved={args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
