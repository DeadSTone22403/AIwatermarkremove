using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace AIwatermarkremove.Core;

public sealed class OcrProposal
{
    public float[] Box = new float[4];
    public List<float[]> Polygon = new();
    public double DetScore;
    public string Text = "";
    public double RecScore;
    public List<string> Evidence = new();
    public int EvidenceRank;
}

public sealed class OcrDetector : IDisposable
{
    private readonly InferenceSession _det;
    private InferenceSession? _rec;
    private readonly float[] _meanBgr = { 0.406f, 0.456f, 0.485f };
    private readonly float[] _stdBgr = { 0.225f, 0.224f, 0.229f };

    public double DetectionThreshold = 0.5;
    public double RecognitionThreshold = 0.5;
    public double EdgeRatio = 0.08;
    public int MaxRegions = 4;
    public double MaxTotalAreaRatio = 0.12;
    public Dictionary<string, object> LastReport = new();

    public OcrDetector()
    {
        _det = new InferenceSession(Assets.Path_("ppocr_det.onnx"), Ort.Opts(true));
    }

    // ---------- preprocessing ----------
    private static (Img img, int h, int w) PreprocessDet(Img src)
    {
        int maxSide = Math.Max(src.H, src.W);
        double scale = Math.Min(1.0, 960.0 / maxSide);
        int nh = Math.Max(32, (int)(Math.Floor(src.H * scale / 32) * 32));
        int nw = Math.Max(32, (int)(Math.Floor(src.W * scale / 32) * 32));
        var rz = src.ResizeAntialias(nw, nh);
        return (rz, nh, nw);
    }

    private float[] DetTensor(Img rz)
    {
        int plane = rz.W * rz.H;
        var data = new float[3 * plane];
        for (int i = 0; i < plane; i++)
        {
            float r = rz.Rgb[i * 3], g = rz.Rgb[i * 3 + 1], b = rz.Rgb[i * 3 + 2];
            // BGR channel order, ImageNet BGR mean/std
            // 与 transformers 的 PP-OCR det 预处理保持一致：B 用 mean[2]/std[2]，R 用 mean[0]/std[0]
            data[i] = (b - _meanBgr[2]) / _stdBgr[2];
            data[plane + i] = (g - _meanBgr[1]) / _stdBgr[1];
            data[2 * plane + i] = (r - _meanBgr[0]) / _stdBgr[0];
        }
        return data;
    }

    // ---------- DB postprocess ----------
    public List<OcrProposal> Detect(Img img)
    {
        var (rz, nh, nw) = PreprocessDet(img);
        var detData = DetTensor(rz);
        var dumpT = Environment.GetEnvironmentVariable("AIWATERMARK_DUMP_TENSOR");
        if (!string.IsNullOrEmpty(dumpT) && !System.IO.File.Exists(dumpT))
        {
            System.IO.File.WriteAllText(dumpT + ".txt", $"{nw} {nh}");
            var rawT = new byte[detData.Length * 4];
            Buffer.BlockCopy(detData, 0, rawT, 0, rawT.Length);
            System.IO.File.WriteAllBytes(dumpT, rawT);
        }
        var input = Ort.Tensor(detData, 1, 3, nh, nw);
        using var res = _det.Run(new[] { NamedOnnxValue.CreateFromTensor("pixel_values", input) });
        var logits = res.First(r => r.Name == "logits").AsTensor<float>();
        int ph = logits.Dimensions[2], pw = logits.Dimensions[3];
        var prob = new float[ph * pw];
        for (int i = 0; i < prob.Length; i++) prob[i] = logits[0, 0, i / pw, i % pw];

        var bitmap = new Mat(ph, pw, MatType.CV_8UC1);
        var bytes = new byte[ph * pw];
        for (int i = 0; i < bytes.Length; i++) bytes[i] = prob[i] > 0.3f ? (byte)255 : (byte)0;
        System.Runtime.InteropServices.Marshal.Copy(bytes, 0, bitmap.Data, bytes.Length);

        var dumpPath = Environment.GetEnvironmentVariable("AIWATERMARK_DUMP_DET");
        if (!string.IsNullOrEmpty(dumpPath) && !System.IO.File.Exists(dumpPath))
        {
            System.IO.File.WriteAllText(dumpPath + ".txt", $"{pw} {ph} {img.W} {img.H}");
            var raw = new byte[prob.Length * 4];
            Buffer.BlockCopy(prob, 0, raw, 0, raw.Length);
            System.IO.File.WriteAllBytes(dumpPath, raw);
        }

        Cv2.FindContours(bitmap, out var contours, out _, RetrievalModes.List,
            ContourApproximationModes.ApproxSimple);
        bitmap.Dispose();

        var proposals = new List<OcrProposal>();
        foreach (var contour in contours.Take(1000))
        {
            var (points, shortSide) = MiniBoxes(contour);
            if (shortSide < 3) continue;
            double score = BoxScore(prob, pw, ph, points);
            if (0.6 > score) continue;
            var unclipped = Unclip(points, 1.5f);
            var (points2, shortSide2) = MiniBoxes(unclipped);
            if (shortSide2 < 5) continue;

            double sx = (double)img.W / pw, sy = (double)img.H / ph;
            var polygon = points2.Select(p => new[] { (float)(p.X * sx), (float)(p.Y * sy) }).ToList();
            float[] box =
            {
                polygon.Min(p => p[0]), polygon.Min(p => p[1]),
                polygon.Max(p => p[0]), polygon.Max(p => p[1])
            };
            if (box[2] <= box[0] || box[3] <= box[1]) continue;

            int cx1 = Math.Max(0, (int)Math.Floor(box[0])), cy1 = Math.Max(0, (int)Math.Floor(box[1]));
            int cx2 = Math.Min(img.W, (int)Math.Ceiling(box[2])), cy2 = Math.Min(img.H, (int)Math.Ceiling(box[3]));
            if (cx2 <= cx1 || cy2 <= cy1) continue;
            var crop = Crop(img, cx1, cy1, cx2, cy2);
            var (text, recScore) = Recognize(crop);
            proposals.Add(new OcrProposal
            {
                Box = box, Polygon = polygon, DetScore = score, Text = text, RecScore = recScore
            });
        }
        return proposals;
    }

    private static Img Crop(Img src, int x1, int y1, int x2, int y2)
    {
        var dst = new Img(x2 - x1, y2 - y1);
        for (int y = y1; y < y2; y++)
            Array.Copy(src.Rgb, (y * src.W + x1) * 3, dst.Rgb, ((y - y1) * dst.W) * 3, dst.W * 3);
        return dst;
    }

    private static (Point2f[] pts, double shortSide) MiniBoxes(Point[] contour)
    {
        var rect = Cv2.MinAreaRect(contour);
        var points = Cv2.BoxPoints(rect);
        var sorted = points.OrderBy(p => p.X).ToArray();
        int i1 = 0, i2 = 2, i3 = 3, i4 = 1;
        if (sorted[1].Y > sorted[0].Y) { i1 = 0; i4 = 1; } else { i1 = 1; i4 = 0; }
        if (sorted[3].Y > sorted[2].Y) { i2 = 2; i3 = 3; } else { i2 = 3; i3 = 2; }
        var box = new[] { sorted[i1], sorted[i2], sorted[i3], sorted[i4] };
        return (box, Math.Min(rect.Size.Width, rect.Size.Height));
    }

    private static (Point2f[] pts, double shortSide) MiniBoxes(Point2f[] input)
    {
        var rect = Cv2.MinAreaRect(input);
        var points = Cv2.BoxPoints(rect);
        var sorted = points.OrderBy(p => p.X).ToArray();
        int i1 = 0, i2 = 2, i3 = 3, i4 = 1;
        if (sorted[1].Y > sorted[0].Y) { i1 = 0; i4 = 1; } else { i1 = 1; i4 = 0; }
        if (sorted[3].Y > sorted[2].Y) { i2 = 2; i3 = 3; } else { i2 = 3; i3 = 2; }
        var box = new[] { sorted[i1], sorted[i2], sorted[i3], sorted[i4] };
        return (box, Math.Min(rect.Size.Width, rect.Size.Height));
    }

    private static double BoxScore(float[] prob, int w, int h, Point2f[] box)
    {
        int xmin = Math.Max(0, Math.Min((int)Math.Floor(box.Min(p => p.X)), w - 1));
        int xmax = Math.Max(0, Math.Min((int)Math.Ceiling(box.Max(p => p.X)), w - 1));
        int ymin = Math.Max(0, Math.Min((int)Math.Floor(box.Min(p => p.Y)), h - 1));
        int ymax = Math.Max(0, Math.Min((int)Math.Ceiling(box.Max(p => p.Y)), h - 1));
        using var mask = new Mat(ymax - ymin + 1, xmax - xmin + 1, MatType.CV_8UC1, Scalar.Black);
        var shifted = box.Select(p => new Point((int)(p.X - xmin), (int)(p.Y - ymin))).ToArray();
        Cv2.FillPoly(mask, new[] { shifted }, Scalar.White);
        double sum = 0;
        int count = 0;
        var maskBytes = new byte[(ymax - ymin + 1) * (xmax - xmin + 1)];
        System.Runtime.InteropServices.Marshal.Copy(mask.Data, maskBytes, 0, maskBytes.Length);
        for (int y = ymin; y <= ymax; y++)
            for (int x = xmin; x <= xmax; x++)
                if (maskBytes[(y - ymin) * (xmax - xmin + 1) + (x - xmin)] != 0)
                { sum += prob[y * w + x]; count++; }
        return count > 0 ? sum / count : 0;
    }

    private static Point2f[] Unclip(Point2f[] box, float ratio)
    {
        var poly = box.Select(p => new Point2f(p.X, p.Y)).ToArray();
        using var mat = new Mat(poly.Length, 1, MatType.CV_32FC2);
        mat.SetArray(poly);
        double perimeter = Cv2.ArcLength(mat, true);
        if (perimeter <= 0) return poly;
        double area = Math.Abs(Cv2.ContourArea(mat, true));
        float dist = (float)(area * ratio / perimeter);

        int n = poly.Length;
        float area2 = 0;
        for (int i = 0; i < n; i++)
        {
            var a = poly[i];
            var b = poly[(i + 1) % n];
            area2 += a.X * b.Y - a.Y * b.X;
        }
        bool ccw = area2 > 0;

        var dirs = new Point2f[n];
        for (int i = 0; i < n; i++)
        {
            var a = poly[i];
            var b = poly[(i + 1) % n];
            float dx = b.X - a.X, dy = b.Y - a.Y;
            float len = Math.Max(MathF.Sqrt(dx * dx + dy * dy), 1e-6f);
            dirs[i] = new Point2f(dx / len, dy / len);
        }
        var normals = new Point2f[n];
        for (int i = 0; i < n; i++)
            normals[i] = ccw ? new Point2f(dirs[i].Y, -dirs[i].X) : new Point2f(-dirs[i].Y, dirs[i].X);

        var shifted = new Point2f[n];
        for (int i = 0; i < n; i++)
            shifted[i] = new Point2f(poly[i].X + dist * normals[i].X, poly[i].Y + dist * normals[i].Y);

        var result = new Point2f[n];
        for (int i = 0; i < n; i++)
        {
            int prev = (i - 1 + n) % n;
            float cross = dirs[prev].X * dirs[i].Y - dirs[prev].Y * dirs[i].X;
            bool parallel = Math.Abs(cross) < 1e-6f;
            float crossSafe = parallel ? 1f : cross;
            float vx = shifted[i].X - shifted[prev].X, vy = shifted[i].Y - shifted[prev].Y;
            float t = (vx * dirs[i].Y - vy * dirs[i].X) / crossSafe;
            if (parallel)
            {
                result[i] = new Point2f(
                    poly[i].X + 0.5f * dist * (normals[prev].X + normals[i].X),
                    poly[i].Y + 0.5f * dist * (normals[prev].Y + normals[i].Y));
            }
            else
            {
                result[i] = new Point2f(shifted[prev].X + dirs[prev].X * t, shifted[prev].Y + dirs[prev].Y * t);
            }
        }
        return result;
    }

    // ---------- recognition ----------
    public (string text, double score) Recognize(Img crop)
    {
        _rec ??= new InferenceSession(Assets.Path_("ppocr_rec.onnx"), Ort.Opts(true));
        int h = 48;
        int w = Math.Max(1, (int)Math.Round(crop.W * (double)h / crop.H));
        w = Math.Min(w, 3200);
        var rz = crop.ResizeAntialias(w, h);
        int outW = Math.Max(320, w);
        var data = new float[3 * h * outW];
        int plane = h * outW;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < outW; x++)
            {
                int di = y * outW + x;
                if (x >= w) continue; // zero pad (normalized space)
                int p = (y * w + x) * 3;
                data[di] = (rz.Rgb[p] - 0.5f) / 0.5f;
                data[plane + di] = (rz.Rgb[p + 1] - 0.5f) / 0.5f;
                data[2 * plane + di] = (rz.Rgb[p + 2] - 0.5f) / 0.5f;
            }
        var input = Ort.Tensor(data, 1, 3, h, outW);
        using var res = _rec.Run(new[] { NamedOnnxValue.CreateFromTensor("pixel_values", input) });
        var logits = res.First(r => r.Name == "logits").AsTensor<float>();
        int T = logits.Dimensions[1], C = logits.Dimensions[2];

        var sb = new StringBuilder();
        var probs = new List<double>();
        int prev = -1;
        for (int t = 0; t < T; t++)
        {
            int best = 0;
            float bestV = float.NegativeInfinity;
            for (int c = 0; c < C; c++)
            {
                float v = logits[0, t, c];
                if (v > bestV) { bestV = v; best = c; }
            }
            if (best != prev && best != 0 && best < Assets.Charset.Length)
            {
                sb.Append(Assets.Charset[best]);
                probs.Add(bestV);
            }
            prev = best;
        }
        double score = probs.Count > 0 ? probs.Average() : 0.0;
        return (sb.ToString(), score);
    }

    // ---------- filtering (port of text_detector.filter_watermarks) ----------
    private static readonly (string name, Regex re)[] Strong =
    {
        ("sample", new Regex(@"\bSAMPLE\b")),
        ("preview", new Regex(@"\bPREVIEW\b")),
        ("proof", new Regex(@"\bPROOF\b")),
        ("draft", new Regex(@"\bDRAFT\b")),
        ("watermark", new Regex(@"\bWATER[\s_-]*MARK\b")),
        ("copyright", new Regex(@"\bCOPYRIGHT\b")),
        ("confidential", new Regex(@"\bCONFIDENTIAL\b")),
        ("do_not_copy", new Regex(@"\bDO\s+NOT\s+COPY\b")),
        ("ai_generated", new Regex(@"\bAI[\s_-]*GENERATED\b")),
        ("generated_with", new Regex(@"\bGENERATED\s+WITH\b")),
        ("ai_generated_zh", new Regex(@"(?:由\s*)?AI\s*生成", RegexOptions.IgnoreCase)),
    };

    private static readonly Regex[] Urls =
    {
        new(@"\bhttps?://[^\s]+", RegexOptions.IgnoreCase),
        new(@"\bwww\.[^\s]+", RegexOptions.IgnoreCase),
        new(@"(?<![@\w])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:com|org|net|io|ai|co|cn|dev|app|me|tv)(?:/[^\s]*)?\b",
            RegexOptions.IgnoreCase),
    };

    private static readonly Regex Handle = new(@"(?<![\w@])@[a-z0-9_.-]{2,32}\b", RegexOptions.IgnoreCase);
    private static readonly Regex[] Dates =
    {
        new(@"\b(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])\b"),
        new(@"(?:19|20)\d{2}年(?:0?[1-9]|1[0-2])月(?:0?[1-9]|[12]\d|3[01])日"),
    };

    public List<OcrProposal> FilterWatermarks(List<OcrProposal> proposals, int width, int height)
    {
        double imageArea = Math.Max(1, width * height);
        var cands = new List<(OcrProposal item, double area, string key)>();
        for (int i = 0; i < proposals.Count; i++)
        {
            var p = proposals[i];
            var filtered = NormalizeCandidate(p, width, height);
            if (filtered == null) continue;
            cands.Add((filtered, OwlDetector.Area(filtered.Box),
                $"{filtered.EvidenceRank}|{-filtered.RecScore:R}|{-filtered.DetScore:R}|{filtered.Box[1]:R}|{filtered.Box[0]:R}|{filtered.Box[3]:R}|{filtered.Box[2]:R}|{i}"));
        }
        double totalArea = cands.Sum(c => c.area);
        double ratio = totalArea / imageArea;
        var reasons = new List<string>();
        if (cands.Count > MaxRegions) reasons.Add("max_regions");
        if (ratio > MaxTotalAreaRatio + 1e-12) reasons.Add("max_total_area_ratio");
        if (reasons.Count > 0)
        {
            LastReport = new Dictionary<string, object>
            {
                ["overflow"] = true, ["reasons"] = reasons, ["candidate_count"] = cands.Count,
                ["accepted_count"] = 0, ["total_area_ratio"] = ratio
            };
            return new List<OcrProposal>();
        }
        var ordered = cands
            .OrderBy(c => c.item.EvidenceRank)
            .ThenByDescending(c => c.item.RecScore)
            .ThenByDescending(c => c.item.DetScore)
            .ThenBy(c => c.item.Box[1]).ThenBy(c => c.item.Box[0])
            .ThenBy(c => c.item.Box[3]).ThenBy(c => c.item.Box[2])
            .ThenBy(c => c.key)
            .Select(c => c.item).ToList();
        LastReport = new Dictionary<string, object>
        {
            ["overflow"] = false, ["reasons"] = new List<string>(), ["candidate_count"] = cands.Count,
            ["accepted_count"] = ordered.Count, ["total_area_ratio"] = ratio
        };
        return ordered;
    }

    private OcrProposal? NormalizeCandidate(OcrProposal p, int width, int height)
    {
        var text = (p.Text ?? "").Trim();
        if (text.Length == 0) return null;
        if (p.DetScore < DetectionThreshold) return null;
        if (p.RecScore < RecognitionThreshold) return null;
        if (p.Box[2] <= p.Box[0] || p.Box[3] <= p.Box[1]) return null;

        var normalized = text.Normalize(NormalizationForm.FormKC);
        var upper = Regex.Replace(normalized, @"\s+", " ").Trim().ToUpperInvariant();
        var strong = Strong.Where(s => s.re.IsMatch(upper)).Select(s => "strong_lexical:" + s.name).ToList();
        List<string> evidence;
        int rank;
        if (strong.Count > 0) { evidence = strong; rank = 0; }
        else
        {
            var weak = WeakEvidence(text);
            if (IsEdgeBox(p.Box, width, height))
            {
                if (p.DetScore >= 0.6 && p.RecScore >= 0.6) { evidence = new List<string> { "edge_high_confidence" }; rank = 0; }
                else if (weak.Count > 0) { evidence = new List<string> { "edge_geometry" }.Concat(weak).ToList(); rank = 1; }
                else return null;
            }
            else
            {
                if (weak.Count > 0) { evidence = new List<string> { "edge_geometry" }.Concat(weak).ToList(); rank = 1; }
                else return null;
            }
        }
        return new OcrProposal
        {
            Box = p.Box, Polygon = p.Polygon, DetScore = p.DetScore, Text = text, RecScore = p.RecScore,
            Evidence = evidence, EvidenceRank = rank
        };
    }

    private static List<string> WeakEvidence(string text)
    {
        var e = new List<string>();
        if (Urls.Any(r => r.IsMatch(text))) e.Add("weak_lexical:url");
        if (Handle.IsMatch(text)) e.Add("weak_lexical:handle");
        if (Dates.Any(r => r.IsMatch(text))) e.Add("weak_lexical:date");
        return e;
    }

    private bool IsEdgeBox(float[] b, int width, int height)
    {
        if (width <= 0 || height <= 0) return false;
        double xm = width * EdgeRatio, ym = height * EdgeRatio;
        return b[0] <= xm || b[1] <= ym || b[2] >= width - xm || b[3] >= height - ym;
    }

    public void Dispose()
    {
        _det.Dispose();
        _rec?.Dispose();
    }
}
