using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace AIwatermarkremove.Core;

public sealed class DetectorConfig
{
    public Dictionary<string, double> QueryThresholds = new();
    public HashSet<string> TrustedLabels = new();
    public HashSet<string> GenericTrustedLabels = new();

    public double EdgeRatio, MinWidthRatio, MaxWidthRatio, MinHeightRatio, MaxHeightRatio;
    public double MinAspectRatio, TopEdgeMinScore, MaxAreaRatio, NmsIou, ContainmentOverlap;
    public int MaxRegions;

    public double GenericSingleMinScore, GenericAgreementMinScore;
    public int GenericMinSupportingPrompts;
    public double GenericMinWidthRatio, GenericMaxWidthRatio, GenericMinHeightRatio,
        GenericMaxHeightRatio, GenericMaxAreaRatio, GenericMaxTotalAreaRatio;

    public double ScoreThreshold => MinOfThresholds();
    private double MinOfThresholds()
    {
        double m = double.MaxValue;
        foreach (var v in QueryThresholds.Values) m = Math.Min(m, v);
        return m == double.MaxValue ? 0.05 : m;
    }
}

public sealed class GeminiConfig
{
    public double MinSpatial = 0.18, MinGradient = 0.18;
    public double HintedMinSpatial = 0.15, HintedMinGradient = 0.08;
    public int Version = 1;
}

public sealed class Prompt
{
    [JsonPropertyName("input_ids")] public long[] InputIds = Array.Empty<long>();
    [JsonPropertyName("attention_mask")] public long[] AttentionMask = Array.Empty<long>();
}

public static class Assets
{
    public static string ModelsDir = "";
    public static DetectorConfig Detector = new();
    public static GeminiConfig Gemini = new();
    public static string[] Charset = Array.Empty<string>();
    public static Dictionary<string, Prompt> Prompts = new();
    public static float[] Alpha48 = Array.Empty<float>();
    public static float[] Alpha96 = Array.Empty<float>();

    public static string Path_(string rel) => Path.Combine(ModelsDir, rel);

    public static void Init(string modelsDir)
    {
        ModelsDir = modelsDir;
        LoadDetector();
        LoadGemini();
        Charset = JsonSerializer.Deserialize<string[]>(File.ReadAllText(Path_("ppocr_charset.json")))!;
        Prompts = JsonSerializer.Deserialize<Dictionary<string, Prompt>>(
            File.ReadAllText(Path_("owlv2_prompts.json")),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true, IncludeFields = true })!;
        Alpha48 = LoadBin("assets/alpha48.bin");
        Alpha96 = LoadBin("assets/alpha96.bin");
    }

    private static float[] LoadBin(string rel)
    {
        byte[] b = File.ReadAllBytes(Path_(rel));
        var f = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, f, 0, f.Length * 4);
        return f;
    }

    private static double GetD(JsonElement e, string name, double def)
    {
        if (e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v))
        {
            if (v.ValueKind == JsonValueKind.Number) return v.GetDouble();
        }
        return def;
    }

    private static void LoadDetector()
    {
        var cfg = new DetectorConfig();
        using var doc = JsonDocument.Parse(File.ReadAllText(Path_("assets/watermark_detector.json")));
        var root = doc.RootElement;

        if (root.TryGetProperty("query_thresholds", out var qt))
            foreach (var p in qt.EnumerateObject()) cfg.QueryThresholds[p.Name] = p.Value.GetDouble();
        if (root.TryGetProperty("trusted_labels", out var tl))
            foreach (var v in tl.EnumerateArray()) cfg.TrustedLabels.Add(v.GetString()!);
        if (root.TryGetProperty("generic_trusted_labels", out var gt))
            foreach (var v in gt.EnumerateArray()) cfg.GenericTrustedLabels.Add(v.GetString()!);

        JsonElement geo = root.TryGetProperty("geometry", out var g) ? g : default;
        JsonElement gen = root.TryGetProperty("generic_anywhere", out var gg) ? gg : default;

        cfg.EdgeRatio = GetD(geo, "edge_ratio", 0.08);
        cfg.MinWidthRatio = GetD(geo, "min_width_ratio", 0.03);
        cfg.MaxWidthRatio = GetD(geo, "max_width_ratio", 0.40);
        cfg.MinHeightRatio = GetD(geo, "min_height_ratio", 0.01);
        cfg.MaxHeightRatio = GetD(geo, "max_height_ratio", 0.15);
        cfg.MinAspectRatio = GetD(geo, "min_aspect_ratio", 1.5);
        cfg.TopEdgeMinScore = GetD(geo, "top_edge_min_score", 0.15);
        cfg.MaxAreaRatio = GetD(geo, "max_area_ratio", 0.08);
        cfg.NmsIou = GetD(geo, "nms_iou", 0.35);
        cfg.ContainmentOverlap = GetD(geo, "containment_overlap", 0.75);
        cfg.MaxRegions = Math.Max(1, (int)GetD(geo, "max_regions", 4));

        cfg.GenericSingleMinScore = GetD(gen, "single_min_score", 0.20);
        cfg.GenericAgreementMinScore = GetD(gen, "agreement_min_score", 0.10);
        cfg.GenericMinSupportingPrompts = Math.Max(2, (int)GetD(gen, "min_supporting_prompts", 2));
        cfg.GenericMinWidthRatio = GetD(gen, "min_width_ratio", 0.02);
        cfg.GenericMaxWidthRatio = GetD(gen, "max_width_ratio", 0.60);
        cfg.GenericMinHeightRatio = GetD(gen, "min_height_ratio", 0.01);
        cfg.GenericMaxHeightRatio = GetD(gen, "max_height_ratio", 0.35);
        cfg.GenericMaxAreaRatio = GetD(gen, "max_area_ratio", 0.12);
        cfg.GenericMaxTotalAreaRatio = GetD(gen, "max_total_area_ratio", 0.12);
        Detector = cfg;
    }

    private static void LoadGemini()
    {
        var cfg = new GeminiConfig();
        using var doc = JsonDocument.Parse(File.ReadAllText(Path_("assets/gemini_detector.json")));
        var root = doc.RootElement;
        if (root.TryGetProperty("version", out var v)) cfg.Version = v.GetInt32();
        if (root.TryGetProperty("decision", out var d))
        {
            cfg.MinSpatial = GetD(d, "min_spatial_score", 0.18);
            cfg.MinGradient = GetD(d, "min_gradient_score", 0.18);
            cfg.HintedMinSpatial = GetD(d, "hinted_min_spatial_score", 0.15);
            cfg.HintedMinGradient = GetD(d, "hinted_min_gradient_score", 0.08);
        }
        Gemini = cfg;
    }
}
