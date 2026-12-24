using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace AIwatermarkremove.Core;

public sealed class Candidate
{
    public float[] Box = new float[4];
    public string Label = "";
    public double Score;
    public double RawScore;
    public string Tier = "";
    public List<string> SupportingLabels = new();
    public string? BoxSourceLabel;
}

public static class Ort
{
    public static bool ForceCpu = Environment.GetEnvironmentVariable("AIWATERMARK_CPU") == "1";
    private static bool _dmlTried;
    private static bool _dmlOk;

    public static SessionOptions Opts(bool gpu = false)
    {
        var o = new SessionOptions();
        bool useGpu = gpu && !ForceCpu;
        if (useGpu && !_dmlTried)
        {
            _dmlTried = true;
            try
            {
                using var probe = new SessionOptions();
                probe.AppendExecutionProvider_DML(0);
                _dmlOk = true;
            }
            catch (Exception e)
            {
                _dmlOk = false;
                Console.Error.WriteLine("DirectML unavailable, using CPU: " + e.Message);
            }
        }
        useGpu = useGpu && _dmlOk;
        // DirectML cannot run ORT's fused transformer nodes (FusedMatMulActivation).
        o.GraphOptimizationLevel = useGpu
            ? GraphOptimizationLevel.ORT_ENABLE_BASIC
            : GraphOptimizationLevel.ORT_ENABLE_ALL;
        if (useGpu)
        {
            Console.Error.WriteLine("[ort] using DirectML");
            try { o.AppendExecutionProvider_DML(0); }
            catch (Exception e) { Console.Error.WriteLine("DML append failed: " + e.Message); }
        }
        return o;
    }

    public static DenseTensor<T> Tensor<T>(T[] data, params int[] dims) => new(data, dims);
}

public sealed class OwlDetector : IDisposable
{
    private readonly InferenceSession? _sess;
    private readonly InferenceSession? _vision;
    private readonly InferenceSession? _head;
    private bool _fp16In;
    private bool _fp16Out;
    private static readonly string[] CornerLabels =
        { "watermark", "brand watermark", "logo", "icon", "symbol", "badge", "stamp" };
    private static readonly string[] GenericLabels =
        { "text watermark", "logo watermark", "copyright watermark", "transparent watermark" };

    private static readonly (double, double, double)[] ClipNorm =
    {
        (0.48145466, 0.26862954, 0.0), (0.4578275, 0.26130258, 0.0), (0.40821073, 0.27577711, 0.0)
    };

    public OwlDetector()
    {
        var vp = Assets.Path_("owlv2_vision.onnx");
        var hp = Assets.Path_("owlv2_head.onnx");
        if (System.IO.File.Exists(vp) && System.IO.File.Exists(hp))
        {
            _vision = new InferenceSession(vp, Ort.Opts(true));
            _head = new InferenceSession(hp, Ort.Opts(true));
        }
        else
        {
            _sess = new InferenceSession(Assets.Path_("owlv2.onnx"), Ort.Opts(true));
            _fp16In = _sess.InputMetadata["pixel_values"].ElementType == typeof(Float16);
            _fp16Out = _sess.OutputMetadata["logits"].ElementType == typeof(Float16);
            Console.Error.WriteLine($"[owlv2] fp16 in={_fp16In} out={_fp16Out}");
        }
    }

    private float[] Preprocess(Img img, int batch)
    {
        const int S = 960;
        // Owlv2ImageProcessor: rescale -> pad to square (black) -> gaussian antialias -> resize 960x960
        int side = Math.Max(img.W, img.H);
        Img padded = img;
        if (img.W != img.H)
        {
            padded = new Img(side, side);
            for (int y = 0; y < img.H; y++)
                Array.Copy(img.Rgb, y * img.W * 3, padded.Rgb, y * side * 3, img.W * 3);
        }
        float sigma = MathF.Max(0f, (side / (float)S - 1f) / 2f);
        Img r = sigma > 0 ? BlurForAntiAlias(padded, sigma, sigma) : padded;
        var rz = r.W == S && r.H == S ? r : r.ResizeBilinear(S, S);
        var data = new float[batch * 3 * S * S];
        int plane = S * S;
        for (int b = 0; b < batch; b++)
        {
            int off = b * 3 * plane;
            for (int i = 0; i < plane; i++)
            {
                int p = i * 3;
                data[off + i] = (rz.Rgb[p] - 0.48145466f) / 0.26862954f;
                data[off + plane + i] = (rz.Rgb[p + 1] - 0.4578275f) / 0.26130258f;
                data[off + 2 * plane + i] = (rz.Rgb[p + 2] - 0.40821073f) / 0.27577711f;
            }
        }
        return data;
    }

    private static Img BlurForAntiAlias(Img img, float sigmaW, float sigmaH)
    {
        if (sigmaW <= 0 && sigmaH <= 0) return img;
        using var mat = new Mat(img.H, img.W, MatType.CV_32FC3);
        var arr = new Vec3f[img.W * img.H];
        for (int i = 0; i < arr.Length; i++)
            arr[i] = new Vec3f(img.Rgb[i * 3], img.Rgb[i * 3 + 1], img.Rgb[i * 3 + 2]);
        mat.SetArray(arr);
        int kw = sigmaW > 0 ? (int)(2 * MathF.Ceiling(3 * sigmaW) + 1) : 1;
        int kh = sigmaH > 0 ? (int)(2 * MathF.Ceiling(3 * sigmaH) + 1) : 1;
        using var dst = new Mat();
        Cv2.GaussianBlur(mat, dst, new Size(kw, kh), sigmaW, sigmaH, BorderTypes.Reflect101);
        var outImg = new Img(img.W, img.H);
        var res = new Vec3f[img.W * img.H];
        dst.GetArray(out res);
        for (int i = 0; i < res.Length; i++)
        {
            outImg.Rgb[i * 3] = res[i].Item0;
            outImg.Rgb[i * 3 + 1] = res[i].Item1;
            outImg.Rgb[i * 3 + 2] = res[i].Item2;
        }
        return outImg;
    }

    public List<Candidate> Detect(Img img)
    {
        if (_vision != null && _head != null) return DetectSplit(img);
        var all = new List<Candidate>();
        foreach (var group in new[] { CornerLabels, GenericLabels })
        {
            var labels = group.Where(l => Assets.Detector.QueryThresholds.ContainsKey(l)).ToList();
            if (labels.Count == 0) continue;
            const int BatchSize = 1;
            var pvNamed = PixelTensor(Preprocess(img, BatchSize), BatchSize);
            float w = Math.Max(img.W, img.H);
            for (int start = 0; start < labels.Count; start += BatchSize)
            {
                var chunk = labels.Skip(start).Take(BatchSize).ToList();
                int real = chunk.Count;
                while (chunk.Count < BatchSize) chunk.Add(chunk[0]);
                var ids = new long[BatchSize * 16];
                var am = new long[BatchSize * 16];
                for (int i = 0; i < BatchSize; i++)
                {
                    var pr = Assets.Prompts[chunk[i]];
                    Array.Copy(pr.InputIds, 0, ids, i * 16, 16);
                    Array.Copy(pr.AttentionMask, 0, am, i * 16, 16);
                }
                var feeds = new[]
                {
                    pvNamed,
                    NamedOnnxValue.CreateFromTensor("input_ids", Ort.Tensor(ids, BatchSize, 16)),
                    NamedOnnxValue.CreateFromTensor("attention_mask", Ort.Tensor(am, BatchSize, 16)),
                };
                using var res = _sess!.Run(feeds);
                var logits = Flatten(res.First(r => r.Name == "logits"), _fp16Out);
                var boxes = Flatten(res.First(r => r.Name == "pred_boxes"), _fp16Out);
                int nq = 3600;
                for (int bi = 0; bi < real; bi++)
                {
                    string label = chunk[bi];
                    double thr = Assets.Detector.QueryThresholds[label];
                    for (int q = 0; q < nq; q++)
                    {
                        float score = 1f / (1f + MathF.Exp(-logits[bi * nq + q]));
                        if (score < thr) continue;
                        int bo = (bi * nq + q) * 4;
                        float cx = boxes[bo], cy = boxes[bo + 1], bw = boxes[bo + 2], bh = boxes[bo + 3];
                        all.Add(new Candidate
                        {
                            Label = label,
                            Score = score,
                            RawScore = score,
                            Box = new[]
                            {
                                (cx - bw / 2f) * w, (cy - bh / 2f) * w,
                                (cx + bw / 2f) * w, (cy + bh / 2f) * w
                            },
                        });
                    }
                }
            }
        }
        if (Environment.GetEnvironmentVariable("AIWATERMARK_DUMP_OWL") == "1")
            foreach (var c in all.OrderByDescending(x => x.Score).Take(30))
                Console.Error.WriteLine($"[owl] {c.Label} score={c.Score:F4} box=[{c.Box[0]:F0},{c.Box[1]:F0},{c.Box[2]:F0},{c.Box[3]:F0}]");
        return all;
    }

    /// <summary>Split path: one vision pass per image, then a cheap head per prompt.</summary>
    private List<Candidate> DetectSplit(Img img)
    {
        var all = new List<Candidate>();
        var pv = Ort.Tensor(Preprocess(img, 1), 1, 3, 960, 960);
        float[] featsData, boxesData;
        int nPatch, dim, nq;
        using (var res = _vision!.Run(new[] { NamedOnnxValue.CreateFromTensor("pixel_values", pv) }))
        {
            var feats = res.First(r => r.Name == "image_feats").AsTensor<float>();
            var boxes = res.First(r => r.Name == "pred_boxes").AsTensor<float>();
            nPatch = feats.Dimensions[1];
            dim = feats.Dimensions[2];
            nq = boxes.Dimensions[1];
            featsData = feats.ToArray();
            boxesData = boxes.ToArray();
        }
        var featsTensor = Ort.Tensor(featsData, 1, nPatch, dim);
        float scale = Math.Max(img.W, img.H);
        foreach (var group in new[] { CornerLabels, GenericLabels })
        {
            var labels = group.Where(l => Assets.Detector.QueryThresholds.ContainsKey(l)).ToList();
            foreach (var label in labels)
            {
                var pr = Assets.Prompts[label];
                using var res = _head!.Run(new[]
                {
                    NamedOnnxValue.CreateFromTensor("image_feats", featsTensor),
                    NamedOnnxValue.CreateFromTensor("input_ids", Ort.Tensor(pr.InputIds, 1, 16)),
                    NamedOnnxValue.CreateFromTensor("attention_mask", Ort.Tensor(pr.AttentionMask, 1, 16)),
                });
                var logits = res.First(r => r.Name == "logits").AsTensor<float>();
                double thr = Assets.Detector.QueryThresholds[label];
                for (int q = 0; q < nq; q++)
                {
                    float score = 1f / (1f + MathF.Exp(-logits[0, q, 0]));
                    if (score < thr) continue;
                    float cx = boxesData[q * 4], cy = boxesData[q * 4 + 1];
                    float bw = boxesData[q * 4 + 2], bh = boxesData[q * 4 + 3];
                    all.Add(new Candidate
                    {
                        Label = label,
                        Score = score,
                        RawScore = score,
                        Box = new[]
                        {
                            (cx - bw / 2f) * scale, (cy - bh / 2f) * scale,
                            (cx + bw / 2f) * scale, (cy + bh / 2f) * scale
                        },
                    });
                }
            }
        }
        return all;
    }

    private NamedOnnxValue PixelTensor(float[] data, int b)
    {
        var dims = new[] { b, 3, 960, 960 };
        if (_fp16In)
        {
            var h = new Float16[data.Length];
            for (int i = 0; i < data.Length; i++) h[i] = (Float16)data[i];
            return NamedOnnxValue.CreateFromTensor("pixel_values", new DenseTensor<Float16>(h, dims));
        }
        return NamedOnnxValue.CreateFromTensor("pixel_values", new DenseTensor<float>(data, dims));
    }

    private static float[] Flatten(DisposableNamedOnnxValue v, bool fp16)
    {
        if (fp16)
        {
            var t = v.AsTensor<Float16>();
            int n = 1;
            foreach (var d in t.Dimensions) n *= d;
            var arr = new float[n];
            for (int i = 0; i < n; i++) arr[i] = (float)t.GetValue(i);
            return arr;
        }
        else
        {
            var t = v.AsTensor<float>();
            int n = 1;
            foreach (var d in t.Dimensions) n *= d;
            var arr = new float[n];
            for (int i = 0; i < n; i++) arr[i] = t.GetValue(i);
            return arr;
        }
    }

    // ---------------- filtering (port of detector.filter_watermarks) ----------------
    private sealed class Norm
    {
        public float[] Box = new float[4];
        public string Label = "";
        public double RawScore;
    }

    public (List<Candidate> accepted, Dictionary<string, object> report) FilterWatermarks(
        List<Candidate> boxes, int iw, int ih)
    {
        var cfg = Assets.Detector;
        double shortSide = Math.Min(iw, ih);
        double imageArea = Math.Max(1.0, (double)iw * ih);
        var normalized = new List<Norm>();
        foreach (var item in boxes)
        {
            var n = Normalize(item, iw, ih);
            if (n != null) normalized.Add(n);
        }
        var clusters = Cluster(normalized);
        var accepted = new List<Candidate>();
        foreach (var cluster in clusters)
        {
            var region = AcceptedClusterRegion(cluster, iw, ih, shortSide, imageArea);
            if (region != null) accepted.Add(region);
        }
        accepted = accepted
            .OrderBy(a => a.Tier == "corner_signature" ? 0 : 1)
            .ThenByDescending(a => a.Score)
            .ThenByDescending(a => Area(a.Box))
            .ThenBy(a => a.Box[0]).ThenBy(a => a.Box[1]).ThenBy(a => a.Box[2]).ThenBy(a => a.Box[3])
            .ThenBy(a => a.Label)
            .ToList();

        var corners = accepted.Where(a => a.Tier == "corner_signature").ToList();
        var generics = accepted.Where(a => a.Tier == "generic_anywhere").ToList();
        bool cornerOverflow = corners.Count > cfg.MaxRegions;
        var selected = cornerOverflow ? new List<Candidate>() : new List<Candidate>(corners);
        int remaining = Math.Max(0, cfg.MaxRegions - selected.Count);
        double areaBudget = imageArea * cfg.GenericMaxTotalAreaRatio;
        double genericArea = generics.Sum(g => Area(g.Box));
        var reasons = new List<string>();
        if (generics.Count > remaining) reasons.Add("max_regions");
        if (genericArea > areaBudget + 1e-6) reasons.Add("area_budget");
        if (!cornerOverflow && reasons.Count == 0) selected.AddRange(generics);

        var report = new Dictionary<string, object>
        {
            ["candidate_clusters"] = clusters.Count,
            ["eligible_corner_regions"] = corners.Count,
            ["corner_regions_truncated"] = cornerOverflow,
            ["eligible_generic_regions"] = generics.Count,
            ["generic_overflow"] = reasons.Count > 0,
            ["overflow_reason"] = reasons.Count > 0 ? string.Join("+", reasons) : null!,
            ["generic_area_ratio"] = genericArea / imageArea,
        };
        return (selected, report);
    }

    private Norm? Normalize(Candidate item, int iw, int ih)
    {
        var cfg = Assets.Detector;
        if (!cfg.QueryThresholds.TryGetValue(item.Label, out double thr)) return null;
        double raw = item.Score;
        if (!double.IsFinite(raw)) return null;
        if (raw < thr) return null;
        var b = new float[]
        {
            Math.Clamp(item.Box[0], 0f, iw), Math.Clamp(item.Box[1], 0f, ih),
            Math.Clamp(item.Box[2], 0f, iw), Math.Clamp(item.Box[3], 0f, ih)
        };
        if (b[2] <= b[0] || b[3] <= b[1]) return null;
        return new Norm { Box = b, Label = item.Label, RawScore = raw };
    }

    private List<List<Norm>> Cluster(List<Norm> cands)
    {
        var ranked = cands
            .OrderByDescending(c => c.RawScore)
            .ThenByDescending(c => Area(c.Box))
            .ThenBy(c => c.Box[0]).ThenBy(c => c.Box[1]).ThenBy(c => c.Box[2]).ThenBy(c => c.Box[3])
            .ThenBy(c => c.Label)
            .ToList();
        var clusters = new List<List<Norm>>();
        foreach (var c in ranked)
        {
            var matching = new List<int>();
            for (int i = 0; i < clusters.Count; i++)
                if (clusters[i].Any(o => SameRegion(c.Box, o.Box))) matching.Add(i);
            if (matching.Count == 0) { clusters.Add(new List<Norm> { c }); continue; }
            int primary = matching[0];
            clusters[primary].Add(c);
            for (int k = matching.Count - 1; k >= 1; k--)
            {
                clusters[primary].AddRange(clusters[matching[k]]);
                clusters.RemoveAt(matching[k]);
            }
        }
        return clusters;
    }

    private Candidate? AcceptedClusterRegion(List<Norm> cluster, int iw, int ih, double shortSide, double imageArea)
    {
        var cfg = Assets.Detector;
        var watermarkCandidates = cluster.Where(c => cfg.GenericTrustedLabels.Contains(c.Label)).ToList();
        if (watermarkCandidates.Count == 0) return null;

        var cornerCandidates = watermarkCandidates
            .Where(c => cfg.TrustedLabels.Contains(c.Label) &&
                        FitsCorner(c, iw, ih, shortSide, imageArea)).ToList();
        var genericCandidates = watermarkCandidates
            .Where(c => FitsGeneric(c, shortSide, imageArea)).ToList();

        string tier;
        List<Norm> eligible;
        if (cornerCandidates.Count > 0)
        {
            tier = "corner_signature";
            eligible = genericCandidates.Count > 0 ? genericCandidates : cornerCandidates;
        }
        else if (genericCandidates.Count > 0)
        {
            double best = genericCandidates.Max(c => c.RawScore);
            int prompts = genericCandidates.Select(c => c.Label).Distinct().Count();
            bool strongSingle = best >= cfg.GenericSingleMinScore;
            bool agreement = best >= cfg.GenericAgreementMinScore && prompts >= cfg.GenericMinSupportingPrompts;
            if (!(strongSingle || agreement)) return null;
            tier = "generic_anywhere";
            eligible = genericCandidates;
        }
        else return null;

        var primary = eligible
            .OrderByDescending(c => c.RawScore)
            .ThenByDescending(c => Area(c.Box))
            .ThenBy(c => c.Box[0]).ThenBy(c => c.Box[1]).ThenBy(c => c.Box[2]).ThenBy(c => c.Box[3])
            .ThenBy(c => c.Label)
            .First();

        double bestScore = primary.RawScore;
        var expansions = cluster
            .Where(c => SameRegion(primary.Box, c.Box) && FitsGeneric(c, shortSide, imageArea)
                        && Area(c.Box) > Area(primary.Box) && c.RawScore >= bestScore * 0.5)
            .ToList();
        var expansion = expansions.Count > 0
            ? expansions.OrderByDescending(c => Area(c.Box)).ThenByDescending(c => c.RawScore).First()
            : primary;

        var region = new Candidate
        {
            Box = (float[])expansion.Box.Clone(),
            Label = primary.Label,
            Score = bestScore,
            RawScore = bestScore,
            Tier = tier,
            SupportingLabels = cluster.Select(c => c.Label).Distinct().OrderBy(x => x).ToList(),
        };
        if (expansion.Label != primary.Label) region.BoxSourceLabel = expansion.Label;
        return region;
    }

    private bool FitsCorner(Norm item, int iw, int ih, double shortSide, double imageArea)
    {
        var c = Assets.Detector;
        double x1 = item.Box[0], y1 = item.Box[1], x2 = item.Box[2], y2 = item.Box[3];
        double w = x2 - x1, h = y2 - y1;
        if (!(c.MinWidthRatio <= w / shortSide && w / shortSide <= c.MaxWidthRatio)) return false;
        if (!(c.MinHeightRatio <= h / shortSide && h / shortSide <= c.MaxHeightRatio)) return false;
        if (w / h < c.MinAspectRatio) return false;
        if (w * h / imageArea > c.MaxAreaRatio) return false;
        double gapH = Math.Min(Math.Max(0, x1), Math.Max(0, iw - x2)) / iw;
        double gapV = Math.Min(Math.Max(0, y1), Math.Max(0, ih - y2)) / ih;
        if (gapH > c.EdgeRatio || gapV > c.EdgeRatio) return false;
        string nearest = y1 <= ih - y2 ? "top" : "bottom";
        if (nearest == "top" && item.RawScore < c.TopEdgeMinScore) return false;
        return true;
    }

    private bool FitsGeneric(Norm item, double shortSide, double imageArea)
    {
        var c = Assets.Detector;
        double w = item.Box[2] - item.Box[0], h = item.Box[3] - item.Box[1];
        return c.GenericMinWidthRatio <= w / shortSide && w / shortSide <= c.GenericMaxWidthRatio
            && c.GenericMinHeightRatio <= h / shortSide && h / shortSide <= c.GenericMaxHeightRatio
            && w * h / imageArea <= c.GenericMaxAreaRatio;
    }

    private bool SameRegion(float[] a, float[] b) =>
        Iou(a, b) >= Assets.Detector.NmsIou || IntersectionOverSmaller(a, b) >= Assets.Detector.ContainmentOverlap;

    public static double Area(float[] b) => Math.Max(0, (double)b[2] - b[0]) * Math.Max(0, (double)b[3] - b[1]);

    public static double Iou(float[] a, float[] b)
    {
        double x1 = Math.Max(a[0], b[0]), y1 = Math.Max(a[1], b[1]);
        double x2 = Math.Min(a[2], b[2]), y2 = Math.Min(a[3], b[3]);
        double inter = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
        double uni = Area(a) + Area(b) - inter;
        return uni > 0 ? inter / uni : 0;
    }

    public static double IntersectionOverSmaller(float[] a, float[] b)
    {
        double x1 = Math.Max(a[0], b[0]), y1 = Math.Max(a[1], b[1]);
        double x2 = Math.Min(a[2], b[2]), y2 = Math.Min(a[3], b[3]);
        double inter = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
        double smaller = Math.Min(Area(a), Area(b));
        return smaller > 0 ? inter / smaller : 0;
    }

    public void Dispose()
    {
        _sess?.Dispose();
        _vision?.Dispose();
        _head?.Dispose();
    }
}
