#!/usr/bin/env python3
"""
Generate editable draw.io (.drawio) diagrams matched to the site's warm editorial
palette and export crisp @2x PNGs via local draw.io.app.
"""

from __future__ import annotations

import html
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POSTS_DIR = ROOT / "blog_posts"
DRAWIO_BIN = Path("/Applications/draw.io.app/Contents/MacOS/draw.io")

# Site Editorial Palette
BG_CARD = "#FDFCF9"
BG_PAPER = "#FAF9F5"
BG_NEUTRAL = "#F3F1E9"
BG_TEAL = "#E8F1F2"
BG_SAGE = "#EBF2EC"
BG_WARM = "#F7ECE9"

STROKE_CARD = "#DFDED5"
STROKE_NEUTRAL = "#D5D3C8"
STROKE_TEAL = "#215963"
STROKE_SAGE = "#4D765B"
STROKE_WARM = "#B5624E"

INK = "#202527"
MUTED = "#565F60"
TEAL_INK = "#1B4B54"
WARM_INK = "#8C3220"

FONT = "PingFang SC, Helvetica Neue, Arial, sans-serif"


class Diagram:
    def __init__(self, width: int, height: int, name: str = "Page-1") -> None:
        self.width = width
        self.height = height
        self.name = name
        self._id = 2
        self.cells: list[ET.Element] = []

    def next_id(self) -> str:
        val = str(self._id)
        self._id += 1
        return val

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str = "",
        fill: str = BG_PAPER,
        stroke: str = STROKE_NEUTRAL,
        color: str = INK,
        font_size: int = 13,
        bold: bool = False,
        rounded: int = 1,
        arc_size: int = 10,
        align: str = "center",
        valign: str = "middle",
        stroke_width: float = 1,
        extra: str = "",
    ) -> str:
        cid = self.next_id()
        style = (
            f"rounded={rounded};whiteSpace=wrap;html=1;arcSize={arc_size};"
            f"fillColor={fill};strokeColor={stroke};strokeWidth={stroke_width};"
            f"fontColor={color};fontSize={font_size};fontFamily={FONT};"
            f"fontStyle={1 if bold else 0};align={align};verticalAlign={valign};"
            f"spacingLeft=8;spacingRight=8;spacingTop=4;spacingBottom=4;{extra}"
        )
        cell = ET.Element(
            "mxCell",
            id=cid,
            value=label,
            style=style,
            vertex="1",
            parent="1",
        )
        ET.SubElement(
            cell,
            "mxGeometry",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(h),
            **{"as": "geometry"},
        )
        self.cells.append(cell)
        return cid

    def text(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        color: str = INK,
        font_size: int = 13,
        bold: bool = False,
        align: str = "center",
        valign: str = "middle",
    ) -> str:
        return self.box(
            x,
            y,
            w,
            h,
            label=label,
            fill="none",
            stroke="none",
            color=color,
            font_size=font_size,
            bold=bold,
            rounded=0,
            align=align,
            valign=valign,
            stroke_width=0,
        )

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#7A8485",
        stroke_width: float = 1.4,
        points: list[tuple[float, float]] | None = None,
    ) -> str:
        cid = self.next_id()
        style = (
            f"endArrow=classic;endSize=5;html=1;rounded=1;"
            f"strokeColor={color};strokeWidth={stroke_width};edgeStyle=none;"
        )
        cell = ET.Element(
            "mxCell",
            id=cid,
            value="",
            style=style,
            edge="1",
            parent="1",
        )
        geom = ET.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})
        ET.SubElement(geom, "mxPoint", x=str(x1), y=str(y1), **{"as": "sourcePoint"})
        ET.SubElement(geom, "mxPoint", x=str(x2), y=str(y2), **{"as": "targetPoint"})
        if points:
            arr = ET.SubElement(geom, "Array", **{"as": "points"})
            for px, py in points:
                ET.SubElement(arr, "mxPoint", x=str(px), y=str(py))
        self.cells.append(cell)
        return cid

    def to_xml(self) -> str:
        mxfile = ET.Element("mxfile", host="Electron", type="device")
        diagram = ET.SubElement(mxfile, "diagram", id="diag-1", name=self.name)
        model = ET.SubElement(
            diagram,
            "mxGraphModel",
            dx="0",
            dy="0",
            grid="1",
            gridSize="10",
            guides="1",
            tooltips="1",
            connect="1",
            arrows="1",
            fold="1",
            page="1",
            pageScale="1",
            pageWidth=str(self.width),
            pageHeight=str(self.height),
            background=BG_CARD,
        )
        root = ET.SubElement(model, "root")
        ET.SubElement(root, "mxCell", id="0")
        ET.SubElement(root, "mxCell", id="1", parent="0")
        for c in self.cells:
            root.append(c)
        ET.indent(mxfile, space="  ")
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(mxfile, encoding="unicode") + "\n"


def two_line(title: str, sub: str, title_size: int = 14, sub_size: int = 11.5, title_color: str = INK, sub_color: str = MUTED) -> str:
    return (
        f'<div style="line-height:1.35;">'
        f'<span style="font-size:{title_size}px;font-weight:600;color:{title_color};">{html.escape(title)}</span>'
        f'<br/><span style="font-size:{sub_size}px;font-weight:400;color:{sub_color};">{html.escape(sub)}</span>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# 1. Three Hierarchies (Data / Execution / Hardware)
# ---------------------------------------------------------------------------
def build_three_hierarchies(lang: str) -> Diagram:
    d = Diagram(760, 444, "Three Hierarchies")
    # Outer subtle frame
    d.box(8, 8, 744, 428, fill=BG_CARD, stroke=STROKE_CARD, arc_size=3, stroke_width=1)

    if lang == "zh":
        cols = [
            ("数据层级", ["Tensor", "Tile", "Subtile", "Vector", "Element"]),
            ("执行层级", ["Grid", "Block / CTA", "Warp", "Thread / Lane", "Instruction"]),
            ("硬件层级", ["Device", "SM / CU", "Warp Scheduler", "Execution Unit", "Register / ALU"]),
        ]
        note = "示意性层级：数据、执行与物理硬件并非逐行一一对应；其中 Register 与 ALU 分别承担片上存储与计算功能。"
    else:
        cols = [
            ("Data Hierarchy", ["Tensor", "Tile", "Subtile", "Vector", "Element"]),
            ("Execution Hierarchy", ["Grid", "Block / CTA", "Warp", "Thread / Lane", "Instruction"]),
            ("Hardware Hierarchy", ["Device", "SM / CU", "Warp Scheduler", "Execution Unit", "Register / ALU"]),
        ]
        note = "Indicative hierarchy: data, execution, and hardware layers do not map strictly 1-to-1 row by row; Registers and ALUs handle storage and compute respectively."

    xs = [32, 273, 514]
    col_w = 214
    y_start = 66
    box_h = 40
    step_y = 64

    for col_idx, (title, items) in enumerate(cols):
        cx = xs[col_idx]
        d.text(cx, 24, col_w, 30, title, color=INK, font_size=15, bold=True)
        for row_idx, item in enumerate(items):
            y = y_start + row_idx * step_y
            is_top = row_idx == 0
            d.box(
                cx,
                y,
                col_w,
                box_h,
                label=item,
                fill=BG_TEAL if is_top else BG_PAPER,
                stroke=STROKE_TEAL if is_top else STROKE_NEUTRAL,
                color=TEAL_INK if is_top else INK,
                font_size=13.5,
                bold=is_top,
                arc_size=18,
                stroke_width=1.3 if is_top else 1,
            )
            if row_idx < len(items) - 1:
                mid_x = cx + col_w / 2
                d.arrow(mid_x, y + box_h + 2, mid_x, y + step_y - 2)

    d.text(32, 386, 696, 38, note, color=MUTED, font_size=12, align="left", valign="middle")
    return d


# ---------------------------------------------------------------------------
# 2. GPU Optimization Stack (Graph -> Kernel -> Data/Exec -> Hardware)
# ---------------------------------------------------------------------------
def build_gpu_stack(lang: str) -> Diagram:
    d = Diagram(760, 524, "GPU Optimization Stack")
    d.box(8, 8, 744, 508, fill=BG_CARD, stroke=STROKE_CARD, arc_size=3)

    if lang == "zh":
        l1 = two_line("计算图（Computational Graph）", "Operator 及其依赖关系 · 例如 MatMul → Add → ReLU", 15, 12)
        a1 = "Graph Compiler（可选）：算子融合、拆分、调度规划"
        l2_title = "GPU Kernel 程序"
        l2_left = two_line("Triton", "Tile 级编程", 14, 11.5, TEAL_INK, MUTED)
        l2_right = two_line("CUDA C++", "更显式的线程及硬件控制", 14, 11.5, INK, MUTED)
        l2_foot = "由程序员手写，或由上层编译器生成"
        a2 = "Kernel Compiler：优化、布局映射、指令生成"
        l3_left = two_line("数据组织", "Tensor → Tile → Element · 布局、访存、数据复用", 14, 11.5)
        l3_right = two_line("执行组织", "Grid → Block → Warp → Thread · 线程映射、协作与同步", 14, 11.5)
        a3 = "机器指令 + Kernel Launch + 硬件调度"
        l4 = two_line("GPU 硬件执行", "SM / Tensor Core / Register / Shared Memory", 15, 12, WARM_INK, MUTED)
    else:
        l1 = two_line("Computational Graph", "Operators and dependencies · e.g., MatMul → Add → ReLU", 15, 12)
        a1 = "Graph Compiler (optional): Operator fusion, splitting, scheduling"
        l2_title = "GPU Kernel Program"
        l2_left = two_line("Triton", "Tile-level programming", 14, 11.5, TEAL_INK, MUTED)
        l2_right = two_line("CUDA C++", "Explicit thread & hardware control", 14, 11.5, INK, MUTED)
        l2_foot = "Handwritten by engineers or generated by upper-level compilers"
        a2 = "Kernel Compiler: Optimization, layout mapping, instruction codegen"
        l3_left = two_line("Data Organization", "Tensor → Tile → Element · layout, access, reuse", 14, 11.5)
        l3_right = two_line("Execution Organization", "Grid → Block → Warp → Thread · mapping & sync", 14, 11.5)
        a3 = "Machine Instructions + Kernel Launch + Hardware Scheduling"
        l4 = two_line("GPU Hardware Execution", "SM / Tensor Core / Register / Shared Memory", 15, 12, WARM_INK, MUTED)

    # Layer 1
    d.box(32, 24, 696, 68, label=l1, fill=BG_PAPER, stroke=STROKE_NEUTRAL, arc_size=12)
    d.arrow(380, 94, 380, 128)
    d.text(392, 97, 340, 26, a1, color=MUTED, font_size=12, align="left")

    # Layer 2 container
    d.box(32, 132, 696, 130, fill=BG_TEAL, stroke=STROKE_TEAL, arc_size=8, stroke_width=1.2)
    d.text(32, 140, 696, 26, l2_title, color=TEAL_INK, font_size=15, bold=True)
    d.box(52, 172, 316, 54, label=l2_left, fill=BG_CARD, stroke=STROKE_TEAL, arc_size=14)
    d.box(392, 172, 316, 54, label=l2_right, fill=BG_CARD, stroke=STROKE_NEUTRAL, arc_size=14)
    d.text(32, 232, 696, 24, l2_foot, color=MUTED, font_size=12)

    d.arrow(380, 264, 380, 298)
    d.text(392, 267, 340, 26, a2, color=MUTED, font_size=12, align="left")

    # Layer 3 side-by-side
    d.box(32, 302, 336, 78, label=l3_left, fill=BG_PAPER, stroke=STROKE_NEUTRAL, arc_size=12)
    d.box(392, 302, 336, 78, label=l3_right, fill=BG_PAPER, stroke=STROKE_NEUTRAL, arc_size=12)

    d.arrow(380, 382, 380, 416)
    d.text(392, 385, 340, 26, a3, color=MUTED, font_size=12, align="left")

    # Layer 4 Hardware
    d.box(32, 420, 696, 72, label=l4, fill=BG_WARM, stroke=STROKE_WARM, arc_size=12, stroke_width=1.2)
    return d


# ---------------------------------------------------------------------------
# 3. Triton vs CUDA C++ Compilation Pipeline
# ---------------------------------------------------------------------------
def build_triton_vs_cuda_compile(lang: str) -> Diagram:
    d = Diagram(760, 470, "Compilation Paths")
    d.box(8, 8, 744, 454, fill=BG_CARD, stroke=STROKE_CARD, arc_size=3)

    if lang == "zh":
        t_comp = two_line("Triton Compiler", "TTIR / TTGIR / LLVM IR", 14, 11.5)
        c_comp = two_line("CUDA Compiler", "NVCC / NVVM 等", 14, 11.5)
        sass = two_line("机器指令（SASS）", "由目标架构相关后端生成", 14.5, 11.5, WARM_INK, MUTED)
        gpu = "NVIDIA GPU 执行"
        note = "简化示意：两条编译路径均可经过 PTX 最终生成目标 GPU 机器码（SASS）；实际工具链还涉及主机代码编译、链接与 JIT 等环节。"
    else:
        t_comp = two_line("Triton Compiler", "TTIR / TTGIR / LLVM IR", 14, 11.5)
        c_comp = two_line("CUDA Compiler", "NVCC / NVVM", 14, 11.5)
        sass = two_line("Machine Instructions (SASS)", "Generated by architecture-specific backend", 14.5, 11.5, WARM_INK, MUTED)
        gpu = "NVIDIA GPU Execution"
        note = "Simplified view: both paths lower through PTX to target GPU machine code (SASS); real toolchains also include host compilation, linking, and JIT."

    lx, rx, bw = 44, 412, 304
    lmid, rmid = lx + bw / 2, rx + bw / 2

    # Column headings
    d.text(lx, 20, bw, 28, "Triton", color=TEAL_INK, font_size=16, bold=True)
    d.text(rx, 20, bw, 28, "CUDA C++", color=INK, font_size=16, bold=True)

    # Row 1: Source
    d.box(lx, 54, bw, 44, "Triton Source", fill=BG_TEAL, stroke=STROKE_TEAL, color=TEAL_INK, font_size=14, bold=True, arc_size=16)
    d.box(rx, 54, bw, 44, "CUDA C++ Source", fill=BG_SAGE, stroke=STROKE_SAGE, color=INK, font_size=14, bold=True, arc_size=16)

    d.arrow(lmid, 100, lmid, 124)
    d.arrow(rmid, 100, rmid, 124)

    # Row 2: Compiler
    d.box(lx, 128, bw, 56, label=t_comp, fill=BG_PAPER, stroke=STROKE_NEUTRAL, arc_size=14)
    d.box(rx, 128, bw, 56, label=c_comp, fill=BG_PAPER, stroke=STROKE_NEUTRAL, arc_size=14)

    d.arrow(lmid, 186, lmid, 210)
    d.arrow(rmid, 186, rmid, 210)

    # Row 3: PTX
    d.box(lx, 214, bw, 40, "PTX", fill=BG_NEUTRAL, stroke=STROKE_NEUTRAL, color=INK, font_size=14, bold=True, arc_size=16)
    d.box(rx, 214, bw, 40, "PTX", fill=BG_NEUTRAL, stroke=STROKE_NEUTRAL, color=INK, font_size=14, bold=True, arc_size=16)

    # Converging arrows into SASS
    d.arrow(lmid, 256, 380, 294, points=[(lmid, 276), (380, 276)])
    d.arrow(rmid, 256, 380, 294, points=[(rmid, 276), (380, 276)])

    # Row 4: SASS
    d.box(160, 298, 440, 56, label=sass, fill=BG_WARM, stroke=STROKE_WARM, arc_size=14, stroke_width=1.2)
    d.arrow(380, 356, 380, 378)

    # Row 5: GPU
    d.text(160, 380, 440, 28, gpu, color=INK, font_size=15, bold=True)

    # Footnote
    d.text(36, 412, 688, 38, note, color=MUTED, font_size=11.8, align="left")
    return d


# ---------------------------------------------------------------------------
# 4. 1024-Element Vector Addition: Grid -> Block -> Warp -> 32 Threads
# ---------------------------------------------------------------------------
def build_grid_block_warp_thread(lang: str) -> Diagram:
    d = Diagram(780, 558, "Grid Block Warp Thread")
    d.box(8, 8, 764, 542, fill=BG_CARD, stroke=STROKE_CARD, arc_size=3)

    if lang == "zh":
        grid_meta = "1 次 Kernel 启动 · 1024 元素"
        exp_b1 = "展开 Block 1"
        exp_w0 = "展开 Warp 0"
        t_head = "32 个 Thread"
        t_meta = "Warp 0 内的 Lane 编号"
        note = "图中 0–31 是该 Warp 内的线程序号（Lane ID）；对 Block 1 来说，它们实际处理的是全局元素 256–287。"
    else:
        grid_meta = "1 Kernel Launch · 1024 elements"
        exp_b1 = "Expand Block 1"
        exp_w0 = "Expand Warp 0"
        t_head = "32 Threads"
        t_meta = "Intra-warp lane indices in Warp 0"
        note = "Indices 0–31 are intra-warp lane IDs; within Block 1 they process global elements 256–287."

    # 1. Grid container
    d.box(28, 22, 724, 102, fill=BG_PAPER, stroke=STROKE_NEUTRAL, arc_size=8)
    d.text(42, 28, 220, 24, "Grid", color=INK, font_size=14.5, bold=True, align="left")
    d.text(460, 28, 278, 24, grid_meta, color=MUTED, font_size=12, align="right")

    blocks = [("Block 0", "0–255"), ("Block 1", "256–511"), ("Block 2", "512–767"), ("Block 3", "768–1023")]
    for i, (bname, brange) in enumerate(blocks):
        bx = 44 + i * 176
        hi = i == 1
        d.box(
            bx,
            58,
            164,
            54,
            label=two_line(bname, brange, 13.5, 11.5, TEAL_INK if hi else INK, MUTED),
            fill=BG_TEAL if hi else BG_CARD,
            stroke=STROKE_TEAL if hi else STROKE_NEUTRAL,
            arc_size=14,
            stroke_width=1.4 if hi else 1,
        )

    d.arrow(390, 126, 390, 158)
    d.text(402, 129, 200, 24, exp_b1, color=TEAL_INK, font_size=12, bold=True, align="left")

    # 2. Block 1 container (8 warps)
    d.box(28, 162, 724, 150, fill=BG_PAPER, stroke=STROKE_NEUTRAL, arc_size=8)
    d.text(42, 168, 220, 24, "Block 1", color=TEAL_INK, font_size=14.5, bold=True, align="left")
    d.text(500, 168, 238, 24, "256 Threads (8 Warps)", color=MUTED, font_size=12, align="right")

    for i in range(8):
        row = i // 4
        col = i % 4
        wx = 44 + col * 176
        wy = 198 + row * 54
        hi = i == 0
        d.box(
            wx,
            wy,
            164,
            46,
            label=two_line(f"Warp {i}", "32 threads", 13, 11, TEAL_INK if hi else INK, MUTED),
            fill=BG_TEAL if hi else BG_SAGE,
            stroke=STROKE_TEAL if hi else "#C5D7CB",
            arc_size=14,
            stroke_width=1.4 if hi else 1,
        )

    d.arrow(390, 314, 390, 346)
    d.text(402, 317, 200, 24, exp_w0, color=WARM_INK, font_size=12, bold=True, align="left")

    # 3. 32 Threads container (4x8 grid)
    d.box(28, 350, 724, 156, fill=BG_PAPER, stroke=STROKE_NEUTRAL, arc_size=8)
    d.text(42, 356, 220, 24, t_head, color=INK, font_size=14, bold=True, align="left")
    d.text(450, 356, 288, 24, t_meta, color=MUTED, font_size=11.8, align="right")

    for t in range(32):
        r = t // 8
        c = t % 8
        tx = 44 + c * 88
        ty = 386 + r * 28
        d.box(
            tx,
            ty,
            80,
            22,
            label=str(t),
            fill=BG_WARM,
            stroke=STROKE_WARM,
            color=WARM_INK,
            font_size=11.5,
            bold=True,
            arc_size=22,
            stroke_width=0.9,
        )

    d.text(28, 512, 724, 30, note, color=MUTED, font_size=12, align="left")
    return d


# ---------------------------------------------------------------------------
# 5. GPU SM Execution Architecture (GPU -> SM 0/1/2 -> Blocks -> Warps)
# ---------------------------------------------------------------------------
def build_gpu_sm_execution(lang: str) -> Diagram:
    d = Diagram(780, 412, "GPU SM Execution")
    d.box(8, 8, 764, 396, fill=BG_CARD, stroke=STROKE_CARD, arc_size=3)

    if lang == "zh":
        gpu_lbl = two_line("GPU", "包含多个 SM（Streaming Multiprocessor）", 15, 12, TEAL_INK, MUTED)
        note = "示意：一个 SM 可以同时驻留多个 Block，每个 Block 包含多个 Warp；实际并发数量受 Registers、Shared Memory 与硬件上限约束。"
    else:
        gpu_lbl = two_line("GPU", "Contains multiple SMs (Streaming Multiprocessors)", 15, 12, TEAL_INK, MUTED)
        note = "Schematic: each SM hosts multiple resident Blocks, each split into Warps; actual concurrency is bounded by registers, Shared Memory, and hardware limits."

    # GPU top box
    d.box(210, 22, 360, 56, label=gpu_lbl, fill=BG_TEAL, stroke=STROKE_TEAL, arc_size=14, stroke_width=1.2)

    sm_xs = [28, 278, 528]
    sm_w = 224

    for idx, sx in enumerate(sm_xs):
        mid = sx + sm_w / 2
        if idx == 1:
            d.arrow(390, 80, mid, 112)
        else:
            d.arrow(390, 80, mid, 112, points=[(390, 96), (mid, 96)])

        # SM container
        d.box(sx, 116, sm_w, 240, fill=BG_PAPER, stroke=STROKE_NEUTRAL, arc_size=6)
        d.text(sx, 122, sm_w, 26, f"SM {idx}", color=INK, font_size=14.5, bold=True)

        # Two blocks inside each SM
        for b_idx in range(2):
            by = 152 + b_idx * 98
            d.box(sx + 12, by, sm_w - 24, 88, fill=BG_TEAL, stroke="#B7CDD1", arc_size=10)
            d.text(sx + 12, by + 3, sm_w - 24, 20, "Block", color=TEAL_INK, font_size=12.5, bold=True)
            for w_idx in range(4):
                wr = w_idx // 2
                wc = w_idx % 2
                wx = sx + 22 + wc * 92
                wy = by + 26 + wr * 28
                d.box(
                    wx,
                    wy,
                    84,
                    22,
                    label=f"W{w_idx}",
                    fill=BG_SAGE,
                    stroke="#BFD4C6",
                    color=INK,
                    font_size=11.5,
                    bold=True,
                    arc_size=20,
                    stroke_width=0.9,
                )

    d.text(28, 364, 724, 34, note, color=MUTED, font_size=12, align="left")
    return d


SPECS = [
    ("2026-10-28-triton-vs-cuda-cpp", "three-hierarchies", build_three_hierarchies),
    ("2026-10-31-gpu-kernel-optimization", "gpu-stack", build_gpu_stack),
    ("2026-10-31-gpu-kernel-optimization", "triton-vs-cuda-compile", build_triton_vs_cuda_compile),
    ("2026-10-31-gpu-kernel-optimization", "grid-block-warp-thread", build_grid_block_warp_thread),
    ("2026-10-31-gpu-kernel-optimization", "gpu-sm-execution", build_gpu_sm_execution),
]


def main() -> None:
    if not DRAWIO_BIN.exists():
        raise FileNotFoundError(f"draw.io binary not found at {DRAWIO_BIN}")

    exported: list[Path] = []
    for slug, base_name, builder in SPECS:
        assets_dir = POSTS_DIR / slug / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        for lang in ("zh", "en"):
            diag = builder(lang)
            drawio_path = assets_dir / f"{base_name}-{lang}.drawio"
            png_path = assets_dir / f"{base_name}-{lang}.png"
            drawio_path.write_text(diag.to_xml(), encoding="utf-8")

            cmd = [
                str(DRAWIO_BIN),
                "-x",
                "-f",
                "png",
                "-s",
                "2",
                "-b",
                "8",
                "--embed-diagram",
                "-o",
                str(png_path),
                str(drawio_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0 or not png_path.exists():
                raise RuntimeError(f"draw.io export failed for {drawio_path}: {res.stderr}")
            exported.append(png_path)
            print(f"Exported {png_path.relative_to(ROOT)}")

    print(f"Done: {len(exported)} draw.io diagrams generated and exported to PNG.")


if __name__ == "__main__":
    main()
