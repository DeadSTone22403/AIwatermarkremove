using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using OpenCvSharp;

namespace AIwatermarkremove.Core;

public sealed class PipelineResult
{
    public Img Image = null!;
    public string Status = "";
    public List<Region> Regions = new();
    public List<string> Methods = new();
    public bool Passed;
    public int Attempts;
    public Dictionary<string, object> Evidence = new();

    public Dictionary<string, object?> ToJson()
    {
        return new Dictionary<string, object?>
        {
            ["status"] = Status,
            ["methods"] = Methods,
            ["watermarks_found"] = Regions.Count,
            ["regions"] = Regions.Select(r => new Dictionary<string, object?>
            {
                ["box"] = r.Box.Select(v => (double)Math.Round(v, 3)).ToList(),
                ["source"] = r.Source,
                ["score"] = Math.Round(r.Score, 6),
                ["text"] = r.Text,
            }).ToList(),
            ["validation"] = new Dictionary<string, object?>
            {
                ["passed"] = Passed,
                ["attempts"] = Attempts,
            },
        };
    }
}

public sealed class Pipeline : IDisposable
{
    private readonly Localizer _localizer;
    private readonly Inpainter _inpainter;

    public Pipeline()
    {
        _localizer = new Localizer();
        _inpainter = new Inpainter();
    }

    public PipelineResult Process(string imagePath, string? outputPath = null)
    {
        var image = Img.FromFile(imagePath);
        int w = image.W, h = image.H;
        var (regions, localization) = _localizer.Localize(image);
        var res = new PipelineResult { Image = image, Regions = regions, Evidence = localization };
        bool blocked = false;
        if (localization.TryGetValue("safety", out var safetyObj) &&
            safetyObj is Dictionary<string, object> safety &&
            safety.TryGetValue("automatic_removal_blocked", out var ab) && ab is true)
            blocked = true;

        if (regions.Count == 0)
        {
            // OCR fallback path
            var ocr = _localizer.Ocr;
            var proposals = ocr.Detect(image);
            var filtered = ocr.FilterWatermarks(proposals, w, h);
            if (filtered.Count > 0)
            {
                var result = image;
                foreach (var item in filtered)
                {
                    var mask = _inpainter.CreateMask(w, h, new[] { item.Box }, 5, 5);
                    result = _inpainter.InpaintLocal(result, mask);
                    mask.Dispose();
                }
                res.Image = result;
                res.Status = "cleaned";
                res.Methods = new List<string> { "ocr_local_lama" };
                res.Passed = true;
                res.Attempts = 1;
                res.Regions = filtered.Select(f => new Region
                {
                    Box = f.Box, Source = "ocr_text", Score = f.RecScore, Text = f.Text
                }).ToList();
                Save(result, imagePath, outputPath);
                return res;
            }
            res.Status = blocked ? "partial" : "no_watermark";
            res.Passed = false;
            Save(image, imagePath, outputPath);
            return res;
        }

        var current = image;
        var methods = new List<string>();
        foreach (var region in regions)
        {
            current = _inpainter.InpaintLocal(current, region.Mask);
            var method = $"{region.Source}_local_lama";
            if (!methods.Contains(method)) methods.Add(method);
        }

        var residuals = _localizer.LocalizeResiduals(current, regions);
        var overlapping = OverlappingRegions(regions, residuals);
        int attempts = 1;
        if (overlapping.Count > 0)
        {
            foreach (var region in regions)
            {
                if (overlapping.Any(o => OwlDetector.Iou(region.Box, o.Box) >= 0.25))
                {
                    var expanded = Mask.MaxFilter(region.Mask, 9);
                    current = _inpainter.InpaintLocal(current, expanded);
                    expanded.Dispose();
                }
            }
            attempts = 2;
            residuals = _localizer.LocalizeResiduals(current, regions);
            overlapping = OverlappingRegions(regions, residuals);
        }

        res.Image = current;
        res.Methods = methods;
        res.Attempts = attempts;
        res.Passed = overlapping.Count == 0 && !blocked;
        res.Status = res.Passed ? "cleaned" : "partial";
        Save(current, imagePath, outputPath);
        return res;
    }

    public PipelineResult ProcessManual(string imagePath,
        IEnumerable<(double X, double Y, double W, double H)> regions, string? outputPath = null)
    {
        var image = Img.FromFile(imagePath);
        var current = image;
        var accepted = new List<Region>();
        foreach (var r in regions)
        {
            int x1 = (int)Math.Round(r.X * image.W);
            int y1 = (int)Math.Round(r.Y * image.H);
            int x2 = (int)Math.Round((r.X + r.W) * image.W);
            int y2 = (int)Math.Round((r.Y + r.H) * image.H);
            x1 = Math.Clamp(x1, 0, image.W); x2 = Math.Clamp(x2, 0, image.W);
            y1 = Math.Clamp(y1, 0, image.H); y2 = Math.Clamp(y2, 0, image.H);
            if (x2 <= x1 || y2 <= y1) continue;
            var box = new float[] { x1, y1, x2, y2 };
            var mask = _inpainter.CreateMask(image.W, image.H, new[] { box }, 3, 4);
            current = _inpainter.InpaintLocal(current, mask);
            mask.Dispose();
            accepted.Add(new Region { Box = box, Source = "manual_selection", Score = 1.0, Method = "box_mask" });
        }
        if (accepted.Count == 0) throw new InvalidOperationException("No valid manual regions were supplied");
        Save(current, imagePath, outputPath);
        return new PipelineResult
        {
            Image = current,
            Status = "cleaned",
            Regions = accepted,
            Methods = new List<string> { "manual_selection_local_lama" },
            Passed = true,
            Attempts = 1,
        };
    }

    private static List<Region> OverlappingRegions(List<Region> original, List<Region> residual)
        => residual.Where(r => original.Any(o => OwlDetector.Iou(o.Box, r.Box) >= 0.25)).ToList();

    private static void Save(Img img, string inputPath, string? outputPath)
    {
        if (string.IsNullOrEmpty(outputPath)) return;
        var dir = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        var ext = Path.GetExtension(inputPath).ToLowerInvariant();
        bool jpeg = ext is ".jpg" or ".jpeg";
        img.Save(outputPath, jpeg);
    }

    public void Dispose()
    {
        _localizer.Dispose();
        _inpainter.Dispose();
    }
}
