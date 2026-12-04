#!/usr/bin/env python3
"""Generate the dynamic ANE FFN MIL program for given ANE channels and row counts.

Usage: gen_dynamic_ffn_mil.py INTERMEDIATE ROWS[,ROWS...] [STRIDE_ROWS] > program.mil
One function per row count. Row-major surfaces (x, tx, y) are laid out for
STRIDE_ROWS rows (default: the largest row count), so all functions share them.
"""
import sys

HIDDEN = 5120
SEG = 2560
ROTATE = 512
UNIT_INV = "0x1p-7"


def row_elems(width, int8):
    elem = 1 if int8 else 2
    return (width * elem + 63) // 64 * 64 // elem


def buf(dtype, rows, width, stride_width=None):
    s = row_elems(stride_width or width, dtype == "int8")
    plane = rows * s
    return (f"tensor_buffer<{dtype}, shape=[1, 1, {rows}, {width}], strides=[{plane}, {plane}, {s}, 1], "
            "interleave_factors=[1, 1, 1, 1]>")


def function(inter, m, stride_m):
    down = [min(SEG, inter - SEG * i) for i in range((inter + SEG - 1) // SEG)]
    params = [(buf("int8", SEG, m, stride_m), "x0"), (buf("int8", SEG, m, stride_m), "x1"), (buf("fp16", 1, m, stride_m), "tx")]
    params += [(buf("int8", inter, SEG), n) for n in ("wg0", "wu0", "wg1", "wu1")]
    params += [(buf("fp16", inter, 1), "sg"), (buf("fp16", inter, 1), "su")]
    params += [(buf("int8", HIDDEN, w), f"wd{i}") for i, w in enumerate(down)]
    params += [(buf("fp16", HIDDEN, 1), "sd")]
    shapes = {"x0": (SEG, m), "x1": (SEG, m), "tx": (1, m), "sg": (inter, 1), "su": (inter, 1), "sd": (HIDDEN, 1)}
    for n in ("wg0", "wu0", "wg1", "wu1"):
        shapes[n] = (inter, SEG)
    for i, w in enumerate(down):
        shapes[f"wd{i}"] = (HIDDEN, w)
    b = []
    t = lambda dt, r, c: f"tensor<{dt}, [1, 1, {r}, {c}]>"
    for decl, name in params:
        dt = "int8" if "int8" in decl else "fp16"
        b.append(f"{t(dt, *shapes[name])} {name}_t = tensor_buffer_to_tensor<ios17>(input = {name});")
    for k in (0, 1):
        b.append(f"{t('fp16', SEG, m)} x{k}_d = dequantize(input = x{k}_t, scale = fp16({UNIT_INV}));")
    mm = "matmul(transpose_x = bool(false), transpose_y = bool(false), "
    for p, s in (("g", "sg"), ("u", "su")):
        for k in (0, 1):
            b.append(f"{t('fp16', inter, SEG)} w{p}{k}_d = dequantize(input = w{p}{k}_t, scale = fp16({UNIT_INV}));")
            b.append(f"{t('fp16', inter, m)} {p}m{k} = {mm}x = w{p}{k}_d, y = x{k}_d);")
        b.append(f"{t('fp16', inter, m)} {p}m_sum1 = add(x = {p}m0, y = {p}m1);")
        b.append(f"{t('fp16', inter, m)} {p}s = mul(x = {p}m_sum1, y = {s}_t);")
    f = lambda n, e: b.append(f"{t('fp16', inter, m)} {n} = {e};")
    f("gt", "mul(x = gs, y = tx_t)")
    f("gh", "mul(x = gt, y = fp16(0x1p-1))")
    f("th", "tanh(x = gh)")
    f("tp", "add(x = th, y = fp16(0x1p+0))")
    f("silu", "mul(x = gh, y = tp)")
    f("h", "mul(x = silu, y = us)")
    b.append(f"tensor<fp16, [1, {inter}, 1, {m}]> h4 = reshape(x = h, shape = tensor<int32, [4]>([1, {inter}, 1, {m}]));")
    b.append(f"tensor<fp16, [{inter}, {ROTATE}, 1, 1]> rotation = const()[name = string(\"rotation\"), val = "
             f"tensor<fp16, [{inter}, {ROTATE}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(64)))];")
    b.append(f"tensor<fp16, [1, {inter}, 1, {m}]> hr4 = conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32({inter // ROTATE}), "
             "pad = tensor<int32, [4]>([0, 0, 0, 0]), pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, 1]), weight = rotation, x = h4);")
    f("hr", f"reshape(x = hr4, shape = tensor<int32, [4]>([1, 1, {inter}, {m}]))")
    f("habs", "abs(x = hr)")
    r1 = f"tensor<fp16, [1, 1, 1, {m}]>"
    b.append(f"{r1} peak = reduce_max(x = habs, axes = tensor<int32, [1]>([2]), keep_dims = bool(true));")
    b.append(f"{r1} floor = maximum(x = peak, y = fp16(0x1p-9));")
    b.append(f"{r1} inverse = real_div(x = fp16(0x1.fcp+6), y = floor);")
    f("hs", "mul(x = hr, y = inverse)")
    b.append(f"{t('int8', inter, m)} hq = quantize(input = hs, scale = fp16(1), output_dtype = string(\"int8\"));")
    f("hd", f"dequantize(input = hq, scale = fp16({UNIT_INV}))")
    b.append(f"{r1} hscale = mul(x = floor, y = fp16(0x1.0204081020408p+0));")
    begin = 0
    for i, w in enumerate(down):
        b.append(f"{t('fp16', w, m)} hd{i} = slice_by_size(x = hd, begin = tensor<int32, [4]>([0, 0, {begin}, 0]), "
                 f"size = tensor<int32, [4]>([1, 1, {w}, {m}]));")
        b.append(f"{t('fp16', HIDDEN, w)} wd{i}_d = dequantize(input = wd{i}_t, scale = fp16({UNIT_INV}));")
        b.append(f"{t('fp16', HIDDEN, m)} dm{i} = {mm}x = wd{i}_d, y = hd{i});")
        begin += w
    prev = "dm0"
    for i in range(1, len(down)):
        b.append(f"{t('fp16', HIDDEN, m)} dm_sum{i} = add(x = {prev}, y = dm{i});")
        prev = f"dm_sum{i}"
    b.append(f"{t('fp16', HIDDEN, m)} ds = mul(x = {prev}, y = sd_t);")
    b.append(f"{t('fp16', HIDDEN + 1, m)} yt = concat(axis = int32(2), interleave = bool(false), values = (ds, hscale));")
    ys = row_elems(stride_m, False)
    plane = (HIDDEN + 1) * ys
    b.append(f"{buf('fp16', HIDDEN + 1, m, stride_m)} y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = "
             f"tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([{plane}, {plane}, {ys}, 1]));")
    head = ", ".join(f"{d} {n}" for d, n in params)
    lines = [f"    func ffn{inter}_{m}<ios18>({head}) {{"]
    lines += ["        " + line for line in b]
    lines.append("    } -> (y);")
    return "\n".join(lines)


def main():
    inter = int(sys.argv[1])
    rows = [int(r) for r in sys.argv[2].split(",")]
    stride_m = int(sys.argv[3]) if len(sys.argv) > 3 else max(rows)
    assert inter % ROTATE == 0 and all(r <= stride_m for r in rows)
    print("program(1.3)\n{\n" + "\n".join(function(inter, m, stride_m) for m in rows) + "\n}")


main()
