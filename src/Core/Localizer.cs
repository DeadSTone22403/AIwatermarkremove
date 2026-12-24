using System;
using System.Collections.Generic;
using System.Linq;
using OpenCvSharp;

namespace AIwatermarkremove.Core;

public sealed class Region
{
    public float[] Box = new float[4];
    public double Score;
    public string Source = "";
    public string Method = "";
    public Mat Mask = null!;
    public string Profile = "";
    public string Label = "";
    public double RawScore;
    public List<string> ValidationSources = new();
    public List<string> SupportingLabels = new();
    public string Text = "";
    public double DetScore, RecScore;
    public List<string> Evidence = new();
    public string? Layout;
    public double SpatialScore, GradientScore;
    public string? Decision;
    public int ModelVersion = 1;
    public double? SuppressedSpatialScore;
}

public sealed class Localizer : IDisposable
{
    private const double GenericSemanticOnlyMinScore = 0.60;
    private readonly OwlDetector _owl;
    private readonly OcrDetector _ocr;
    public Dictionary<string, object> LastEvidence = new();

    public Localizer()
    {
        _owl = new OwlDetector();
        _ocr = new OcrDetector();
    }

    public OcrDetector Ocr => _ocr;

    public (List<Region> regions, Dictionary<string, object> evidence) Localize(Img img)
    {
        int w = img.W, h = img.H;
        var gem = Gemini.Detect(img);
        var raw = _owl.Detect(img);
        var (accepted, filterReport) = _owl.FilterWatermarks(raw, w, h);
        var semantic = accepted.Select(a => RegionFromBox(a, w, h)).ToList();

        bool genericSemantic = accepted.Any(a => a.Tier == "generic_anywhere");
        bool knownSemantic = accepted.Count > 0 && !genericSemantic;
        bool shouldRunText = genericSemantic || (!gem.Found && !knownSemantic);

        var textRaw = new List<OcrProposal>();
        var textRegions = new List<Region>();
        Dictionary<string, object> textReport = new();
        if (shouldRunText)
        {
            textRaw = _ocr.Detect(img);
            var textAccepted = _ocr.FilterWatermarks(textRaw, w, h);
            textRegions = textAccepted.Select(t => RegionFromText(t, w, h)).ToList();
            textReport = _ocr.LastReport;
        }

        var cornerSemantic = semantic.Where(r => r.Profile != "generic_anywhere").ToList();
        var genericRegions = semantic.Where(r => r.Profile == "generic_anywhere").ToList();
        bool knownPlatform = gem.Found || cornerSemantic.Count > 0;
        if (knownPlatform)
            textRegions = textRegions
                .Where(t => genericRegions.Any(g => OwlDetector.IntersectionOverSmaller(t.Box, g.Box) >= 0.25))
                .ToList();

        var confirmedGeneric = genericRegions
            .Where(r => r.Score >= GenericSemanticOnlyMinScore ||
                        textRegions.Any(t => OwlDetector.IntersectionOverSmaller(r.Box, t.Box) >= 0.25))
            .ToList();
        int suppressed = genericRegions.Count - confirmedGeneric.Count;
        semantic = cornerSemantic.Concat(confirmedGeneric).ToList();

        var evidence = new Dictionary<string, object>();
        if (gem.Found)
        {
            var spatial = RegionFromSpatial(gem, w, h);
            var (regions, arbitration, decisions) = FuseSpatialAndSemantic(spatial, semantic, w, h);
            regions = FuseTextRegions(regions, textRegions);
            evidence["total_proposals"] = raw.Count + textRaw.Count + 1;
            evidence["accepted_regions"] = regions.Count;
            evidence["experts"] = new List<string> { "spatial_template", "open_vocabulary" };
            evidence["arbitration"] = arbitration;
            if (suppressed > 0) evidence["suppressed_generic_regions"] = suppressed;
            RecordOverflow(evidence, filterReport, textReport);
            LastEvidence = evidence;
            return (regions, evidence);
        }

        var fused = FuseTextRegions(semantic, textRegions);
        evidence["total_proposals"] = raw.Count + textRaw.Count;
        evidence["accepted_regions"] = fused.Count;
        evidence["experts"] = shouldRunText
            ? new List<string> { "open_vocabulary", "ocr_text" }
            : new List<string> { "open_vocabulary" };
        if (suppressed > 0) evidence["suppressed_generic_regions"] = suppressed;
        RecordOverflow(evidence, filterReport, textReport);
        LastEvidence = evidence;
        return (fused, evidence);
    }

    private static void RecordOverflow(Dictionary<string, object> evidence,
        Dictionary<string, object> semanticReport, Dictionary<string, object> textReport)
    {
        var overflow = new List<Dictionary<string, object?>>();
        if (semanticReport.TryGetValue("corner_regions_truncated", out var ct) && ct is true)
            overflow.Add(new() { ["expert"] = "open_vocabulary", ["reason"] = "max_regions" });
        if (semanticReport.TryGetValue("generic_overflow", out var go) && go is true)
            overflow.Add(new()
            {
                ["expert"] = "open_vocabulary",
                ["reason"] = semanticReport.TryGetValue("overflow_reason", out var r) && r != null ? r : "candidate_budget"
            });
        if (textReport.TryGetValue("overflow", out var to) && to is true)
        {
            var reasons = textReport.TryGetValue("reasons", out var rr) && rr is List<string> list ? list : new List<string>();
            overflow.Add(new()
            {
                ["expert"] = "ocr_text",
                ["reason"] = reasons.Count > 0 ? string.Join("+", reasons) : "candidate_budget"
            });
        }
        if (overflow.Count > 0)
            evidence["safety"] = new Dictionary<string, object>
            {
                ["automatic_removal_blocked"] = true,
                ["overflow"] = overflow
            };
    }

    // ---------------- region builders ----------------
    public static Region RegionFromBox(Candidate item, int w, int h)
    {
        int padding = Math.Max(6, (int)Math.Round(Math.Min(w, h) * 0.006));
        return new Region
        {
            Box = item.Box,
            Score = item.Score,
            Source = "open_vocabulary",
            Method = "box_mask",
            Mask = Mask.CreateBoxMask(w, h, new[] { item.Box }, padding),
            Label = item.Label,
            RawScore = item.RawScore,
            Profile = item.Tier,
            SupportingLabels = item.SupportingLabels,
        };
    }

    public static Region RegionFromText(OcrProposal item, int w, int h)
    {
        var polygon = item.Polygon.Count >= 3
            ? item.Polygon
            : new List<float[]>
            {
                new[] { item.Box[0], item.Box[1] }, new[] { item.Box[2], item.Box[1] },
                new[] { item.Box[2], item.Box[3] }, new[] { item.Box[0], item.Box[3] }
            };
        int padding = Math.Max(3, (int)Math.Round(Math.Min(w, h) * 0.003));
        return new Region
        {
            Box = item.Box,
            Score = Math.Min(item.DetScore, item.RecScore),
            Source = "ocr_text",
            Method = "polygon_mask",
            Mask = Mask.PolygonMask(w, h, polygon, padding, 2.0),
            Text = item.Text,
            DetScore = item.DetScore,
            RecScore = item.RecScore,
            Evidence = item.Evidence,
            Profile = "generic_ocr",
        };
    }

    public static Region RegionFromSpatial(GeminiDetection d, int w, int h)
    {
        float x = d.X, y = d.Y, size = d.LogoSize;
        return new Region
        {
            Box = new[] { x, y, x + size, y + size },
            Score = d.Confidence,
            Source = "spatial_template",
            Method = "shape_mask",
            Mask = Gemini.CreateMask(w, h, d),
            Layout = d.Layout,
            SpatialScore = d.Spatial,
            GradientScore = d.Gradient,
            Decision = d.Decision,
            ModelVersion = d.ModelVersion,
        };
    }

    // ---------------- fusion ----------------
    public static List<Region> FuseTextRegions(List<Region> existing, List<Region> textRegions)
    {
        var fused = new List<Region>(existing);
        foreach (var text in textRegions)
        {
            var overlaps = new List<int>();
            for (int i = 0; i < fused.Count; i++)
                if (OwlDetector.IntersectionOverSmaller(fused[i].Box, text.Box) >= 0.25) overlaps.Add(i);
            if (overlaps.Count == 0) { fused.Add(text); continue; }

            int pi = overlaps[0];
            var primary = fused[pi];
            if (primary.Source == "spatial_template" || primary.Profile == "corner_signature")
            {
                var vs = new HashSet<string>(primary.ValidationSources.Count > 0
                    ? primary.ValidationSources : new List<string> { primary.Source });
                vs.Add("ocr_text");
                primary.ValidationSources = vs.OrderBy(x => x).ToList();
            }
            else
            {
                var vs = new HashSet<string>(text.ValidationSources.Count > 0
                    ? text.ValidationSources : new List<string> { "ocr_text" });
                vs.Add(primary.Source);
                text.ValidationSources = vs.OrderBy(x => x).ToList();
                fused[pi] = text;
            }
            for (int k = overlaps.Count - 1; k >= 1; k--) fused.RemoveAt(overlaps[k]);
        }

        int Priority(Region r) => r.Source switch
        {
            "spatial_template" => 0,
            "open_vocabulary" => 1,
            "ocr_text" => 2,
            _ => 9
        };
        return fused
            .OrderBy(r => Priority(r))
            .ThenBy(r => r.Profile == "corner_signature" ? 0 : 1)
            .ThenByDescending(r => r.Score)
            .ThenBy(r => r.Box[0]).ThenBy(r => r.Box[1]).ThenBy(r => r.Box[2]).ThenBy(r => r.Box[3])
            .ToList();
    }

    private static (List<Region>, string, List<Dictionary<string, object>>) FuseSpatialAndSemantic(
        Region spatial, List<Region> semantic, int w, int h)
    {
        if (semantic.Count == 0) return (new List<Region> { spatial }, "spatial_only", new());

        var decisions = new List<Dictionary<string, object>>();
        Region? overrideRegion = null;
        string? primarySummary = null;
        foreach (var s in semantic)
        {
            var (winner, decision) = Arbitrate(spatial, s, w, h);
            decisions.Add(new Dictionary<string, object>
            {
                ["decision"] = decision,
                ["semantic_box"] = s.Box.Select(v => (double)v).ToList()
            });
            if (primarySummary == null || decision != "spatial_different_corner") primarySummary = decision;
            if (winner == s && decision == "semantic_override")
            {
                overrideRegion = s;
                primarySummary = decision;
                break;
            }
        }

        if (overrideRegion != null)
        {
            overrideRegion.ValidationSources = new List<string> { "open_vocabulary", "spatial_template" };
            var kept = new List<Region> { overrideRegion };
            foreach (var s in semantic)
            {
                if (s == overrideRegion) continue;
                if (kept.Any(k => OwlDetector.IntersectionOverSmaller(s.Box, k.Box) >= 0.75)) continue;
                kept.Add(s);
            }
            return (kept, "semantic_override", decisions);
        }

        var duplicates = semantic
            .Where(s => OwlDetector.IntersectionOverSmaller(spatial.Box, s.Box) >= 0.25).ToList();
        if (duplicates.Count > 0)
        {
            spatial.ValidationSources = new List<string> { "spatial_template", "open_vocabulary" };
            spatial.SupportingLabels = duplicates
                .SelectMany(d => d.SupportingLabels.Count > 0 ? d.SupportingLabels : new List<string> { d.Label })
                .Distinct().OrderBy(x => x).ToList();
        }

        var result = new List<Region> { spatial };
        foreach (var s in semantic)
        {
            if (duplicates.Contains(s)) continue;
            if (s.Profile == "corner_signature") continue;
            if (result.Any(k => OwlDetector.IntersectionOverSmaller(s.Box, k.Box) >= 0.75)) continue;
            result.Add(s);
        }
        return (result, primarySummary ?? "spatial_only", decisions);
    }

    private static (Region winner, string decision) Arbitrate(Region spatial, Region semantic, int w, int h)
    {
        if (Corner(spatial.Box, w, h) != Corner(semantic.Box, w, h)) return (spatial, "spatial_different_corner");
        if (OwlDetector.IntersectionOverSmaller(spatial.Box, semantic.Box) >= 0.25)
            return (spatial, "spatial_overlapping_evidence");
        if (semantic.Score < spatial.Score) return (spatial, "spatial_stronger_score");
        if (EdgeDistance(semantic.Box, w, h) >= EdgeDistance(spatial.Box, w, h))
            return (spatial, "spatial_closer_to_edges");
        semantic.SuppressedSpatialScore = spatial.Score;
        return (semantic, "semantic_override");
    }

    private static (string, string) Corner(float[] box, int w, int h)
    {
        double cx = (box[0] + box[2]) / 2.0, cy = (box[1] + box[3]) / 2.0;
        return (cx < w / 2.0 ? "left" : "right", cy < h / 2.0 ? "top" : "bottom");
    }

    private static double EdgeDistance(float[] box, int w, int h)
    {
        double horizontal = Math.Min(Math.Max(0, box[0]), Math.Max(0, w - box[2]));
        double vertical = Math.Min(Math.Max(0, box[1]), Math.Max(0, h - box[3]));
        return horizontal / Math.Max(1, w) + vertical / Math.Max(1, h);
    }

    // ---------------- residual validation ----------------
    public List<Region> LocalizeResiduals(Img img, List<Region> original)
    {
        int w = img.W, h = img.H;
        var sources = new HashSet<string>(original.Select(r => r.Source));
        foreach (var r in original) foreach (var v in r.ValidationSources) sources.Add(v);

        Region? spatial = null;
        if (sources.Contains("spatial_template"))
        {
            var det = Gemini.Detect(img);
            if (det.Found) spatial = RegionFromSpatial(det, w, h);
        }
        var semantic = new List<Region>();
        if (sources.Contains("open_vocabulary"))
        {
            var raw = _owl.Detect(img);
            var (accepted, _) = _owl.FilterWatermarks(raw, w, h);
            semantic = accepted.Select(a => RegionFromBox(a, w, h)).ToList();
        }
        var text = new List<Region>();
        if (sources.Contains("ocr_text"))
        {
            var proposals = _ocr.Detect(img);
            var acceptedText = _ocr.FilterWatermarks(proposals, w, h);
            text = acceptedText.Select(t => RegionFromText(t, w, h)).ToList();
        }

        List<Region> residuals;
        if (spatial != null && semantic.Count > 0)
            residuals = FuseSpatialAndSemantic(spatial, semantic, w, h).Item1;
        else if (spatial != null) residuals = new List<Region> { spatial };
        else residuals = semantic;

        return FuseTextRegions(residuals, text);
    }

    public void Dispose()
    {
        _owl.Dispose();
        _ocr.Dispose();
    }
}
