using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace AIwatermarkremove.Core;

public sealed class GeminiDetection
{
    public bool Found;
    public double Confidence;
    public int X, Y, LogoSize, Margin;
    public string Layout = "";
    public double Spatial, Gradient, Ranking;
    public string Decision = "rejected";
    public int ModelVersion = 1;
    public float[] AlphaMap = Array.Empty<float>();
}

public static class Gemini
{
    private static readonly (string name, int size, int margin)[] KnownLayouts =
    {
        ("gemini_2k_20260520", 96, 192),
        ("gemini_1k_current", 48, 32),
        ("gemini_large_legacy", 96, 64),
    };

    private static float[] AlphaFor(int size) => size == 48 ? Assets.Alpha48 : Assets.Alpha96;

    private static double Ncc(float[] a, float[] b)
    {
        int n = a.Length;
        double ma = 0, mb = 0;
        for (int i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
        ma /= n; mb /= n;
        double num = 0, sa = 0, sb = 0;
        for (int i = 0; i < n; i++)
        {
            double da = a[i] - ma, db = b[i] - mb;
            num += da * db; sa += da * da; sb += db * db;
        }
        double den = Math.Sqrt(sa * sb);
        return den < 1e-10 ? 0 : num / den;
    }

    private static float[] SobelMag(float[] gray, int w, int h)
    {
        using var mat = new Mat(h, w, MatType.CV_32FC1);
        mat.SetArray(gray);
        using var gx = new Mat();
        using var gy = new Mat();
        using var mag = new Mat();
        Cv2.Sobel(mat, gx, MatType.CV_32F, 1, 0, 3);
        Cv2.Sobel(mat, gy, MatType.CV_32F, 0, 1, 3);
        Cv2.Magnitude(gx, gy, mag);
        mag.GetArray(out float[] res);
        return res;
    }

    private static (double spatial, double gradient) ScorePatch(float[] gray, int gw, int x, int y, int size, float[] alpha)
    {
        var patch = new float[size * size];
        for (int r = 0; r < size; r++)
            Array.Copy(gray, (y + r) * gw + x, patch, r * size, size);
        double spatial = Ncc(patch, alpha);
        var pMag = SobelMag(patch, size, size);
        var aMag = SobelMag(alpha, size, size);
        double gradient = Ncc(pMag, aMag);
        return (spatial, gradient);
    }

    private static GeminiDetection? CandidateAt(float[] gray, int gw, int gh, int size, int margin,
        string layout, int x, int y)
    {
        if (x < 0 || y < 0 || x + size > gw || y + size > gh) return null;
        var alpha = AlphaFor(size);
        var (spatial, gradient) = ScorePatch(gray, gw, x, y, size, alpha);
        return new GeminiDetection
        {
            X = x, Y = y, LogoSize = size, Margin = margin, Layout = layout,
            AlphaMap = alpha, Spatial = spatial, Gradient = gradient,
            Ranking = spatial + 0.8 * Math.Max(0, gradient)
        };
    }

    private static GeminiDetection? BestLayoutCandidate(float[] gray, int gw, int gh, int size, int margin, string layout)
    {
        int baseX = gw - margin - size;
        int baseY = gh - margin - size;
        GeminiDetection? best = null;
        for (int dx = -24; dx <= 24; dx += 4)
            for (int dy = -24; dy <= 24; dy += 4)
            {
                var c = CandidateAt(gray, gw, gh, size, margin, layout, baseX + dx, baseY + dy);
                if (c != null && (best == null || c.Ranking > best.Ranking)) best = c;
            }
        if (best == null) return null;
        int cx = best.X, cy = best.Y;
        for (int dx = -3; dx <= 3; dx++)
            for (int dy = -3; dy <= 3; dy++)
            {
                var c = CandidateAt(gray, gw, gh, size, margin, layout, cx + dx, cy + dy);
                if (c != null && c.Ranking > best.Ranking) best = c;
            }
        return best;
    }

    public static GeminiDetection Detect(Img img)
    {
        var gray = img.ToGray();
        int gw = img.W, gh = img.H;
        long longSide = Math.Max(gw, gh), shortSide = Math.Min(gw, gh);
        var layouts = longSide >= 2048 && shortSide >= 600
            ? new[] { KnownLayouts[0], KnownLayouts[2] }
            : new[] { KnownLayouts[1], KnownLayouts[2] };

        var candidates = new List<GeminiDetection>();
        foreach (var l in layouts)
        {
            var c = BestLayoutCandidate(gray, gw, gh, l.size, l.margin, l.name);
            if (c != null) candidates.Add(c);
        }
        if (candidates.Count == 0) return new GeminiDetection { Found = false, Confidence = 0 };
        var best = candidates.OrderByDescending(c => c.Ranking).First();

        var cfg = Assets.Gemini;
        bool trained = best.Spatial >= cfg.MinSpatial && best.Gradient >= cfg.MinGradient;
        double conf = Math.Clamp((Math.Max(0, best.Spatial) + Math.Max(0, best.Gradient)) / 2.0, 0, 1);
        best.Found = trained;
        best.Confidence = conf;
        best.Decision = trained ? "trained_match" : "rejected";
        best.ModelVersion = cfg.Version;
        return best;
    }

    public static Mat CreateMask(int width, int height, GeminiDetection d)
    {
        int size = d.LogoSize;
        var alpha = d.AlphaMap;
        var core = new Mat(size, size, MatType.CV_8UC1, Scalar.Black);
        var bytes = new byte[size * size];
        for (int i = 0; i < bytes.Length; i++) bytes[i] = alpha[i] > 0.02f ? (byte)255 : (byte)0;
        System.Runtime.InteropServices.Marshal.Copy(bytes, 0, core.Data, bytes.Length);
        using var kernel = Cv2.GetStructuringElement(MorphShapes.Rect, new Size(5, 5));
        Cv2.Dilate(core, core, kernel);
        Cv2.GaussianBlur(core, core, new Size(0, 0), 2.0);

        var mask = new Mat(height, width, MatType.CV_8UC1, Scalar.Black);
        int w = Math.Min(width - d.X, size), h = Math.Min(height - d.Y, size);
        if (w > 0 && h > 0)
        {
            using var srcRoi = new Mat(core, new Rect(0, 0, w, h));
            using var dstRoi = new Mat(mask, new Rect(d.X, d.Y, w, h));
            srcRoi.CopyTo(dstRoi);
        }
        core.Dispose();
        return mask;
    }
}

public static class Mask
{
    public static Mat CreateBoxMask(int width, int height, IEnumerable<float[]> boxes, int padding = 3, int feather = 4)
    {
        var mask = new Mat(height, width, MatType.CV_8UC1, Scalar.Black);
        foreach (var b in boxes)
        {
            int x1 = Math.Max(0, (int)(b[0] - padding));
            int y1 = Math.Max(0, (int)(b[1] - padding));
            int x2 = Math.Min(width, (int)(b[2] + padding));
            int y2 = Math.Min(height, (int)(b[3] + padding));
            if (x2 <= x1 || y2 <= y1) continue;
            Cv2.Rectangle(mask, new Rect(x1, y1, x2 - x1 + 1, y2 - y1 + 1), Scalar.White, -1);
        }
        if (feather > 0)
        {
            Cv2.GaussianBlur(mask, mask, new Size(0, 0), feather);
            Cv2.MinMaxLoc(mask, out _, out double max, out _, out _);
            if (max > 0)
            {
                var scale = 255.0 / max;
                mask.ConvertTo(mask, MatType.CV_8UC1, scale);
            }
        }
        return mask;
    }

    public static Mat PolygonMask(int width, int height, List<float[]> polygon, int padding, double blur)
    {
        var mask = new Mat(height, width, MatType.CV_8UC1, Scalar.Black);
        var pts = polygon.Select(p => new Point((int)Math.Round(p[0]), (int)Math.Round(p[1]))).ToArray();
        if (pts.Length >= 3) Cv2.FillPoly(mask, new[] { pts }, Scalar.White);
        int k = padding * 2 + 1;
        using var kernel = Cv2.GetStructuringElement(MorphShapes.Rect, new Size(k, k));
        Cv2.Dilate(mask, mask, kernel);
        Cv2.GaussianBlur(mask, mask, new Size(0, 0), blur);
        return mask;
    }

    public static Rect BoundingRect(Mat mask) => Cv2.BoundingRect(mask);

    public static Mat MaxFilter(Mat mask, int k)
    {
        var dst = new Mat();
        using var kernel = Cv2.GetStructuringElement(MorphShapes.Rect, new Size(k, k));
        Cv2.Dilate(mask, dst, kernel);
        return dst;
    }
}

public sealed class Inpainter : IDisposable
{
    private readonly InferenceSession _sess;
    private const int S = 512;

    public Inpainter()
    {
        _sess = new InferenceSession(Assets.Path_("lama.onnx"), Ort.Opts(false));
    }

    public Mat CreateMask(int width, int height, IEnumerable<float[]> boxes, int padding = 3, int feather = 4)
        => Mask.CreateBoxMask(width, height, boxes, padding, feather);

    public Img InpaintLocal(Img image, Mat mask, int? contextPadding = null)
    {
        var bbox = Mask.BoundingRect(mask);
        if (bbox.Width <= 0 || bbox.Height <= 0) return image.Clone();

        // 水印区域不超过 512 时，按原图分辨率开 512 窗口，模型在真实像素上工作
        if (bbox.Width <= S && bbox.Height <= S)
            return InpaintNativeWindow(image, mask, bbox);

        // 超大选区：退回「裁剪后缩放」路径
        int left = bbox.X, top = bbox.Y, right = bbox.X + bbox.Width, bottom = bbox.Y + bbox.Height;
        int regionSize = Math.Max(right - left, bottom - top);
        int padding = contextPadding ?? Math.Max(96, (int)Math.Round(regionSize * 1.5));
        int cx1 = Math.Max(0, left - padding), cy1 = Math.Max(0, top - padding);
        int cx2 = Math.Min(image.W, right + padding), cy2 = Math.Min(image.H, bottom + padding);
        if (cx2 <= cx1 || cy2 <= cy1) return image.Clone();

        var crop = CropImg(image, cx1, cy1, cx2, cy2);
        using var maskRoi = new Mat(mask, new Rect(cx1, cy1, cx2 - cx1, cy2 - cy1));
        using var maskCrop = maskRoi.Clone();
        var small = RunLama(crop, maskCrop);
        var back = small.ResizeBilinear(crop.W, crop.H);

        var alpha = new byte[crop.W * crop.H];
        System.Runtime.InteropServices.Marshal.Copy(maskCrop.Data, alpha, 0, alpha.Length);
        var cleaned = new Img(crop.W, crop.H);
        for (int i = 0; i < crop.W * crop.H; i++)
        {
            float a = alpha[i] / 255f;
            for (int c = 0; c < 3; c++)
                cleaned.Rgb[i * 3 + c] = Math.Clamp(back.Rgb[i * 3 + c] * a + crop.Rgb[i * 3 + c] * (1 - a), 0f, 1f);
        }

        var result = image.Clone();
        for (int y = 0; y < cleaned.H; y++)
            Array.Copy(cleaned.Rgb, y * cleaned.W * 3, result.Rgb, ((cy1 + y) * image.W + cx1) * 3, cleaned.W * 3);
        return result;
    }

    /// <summary>以水印为中心开 512×512 原生像素窗口，越界用边缘像素补。</summary>
    private Img InpaintNativeWindow(Img image, Mat mask, Rect bbox)
    {
        int cx = bbox.X + bbox.Width / 2, cy = bbox.Y + bbox.Height / 2;
        int winX = cx - S / 2, winY = cy - S / 2;
        if (image.W >= S) winX = Math.Clamp(winX, 0, image.W - S);
        if (image.H >= S) winY = Math.Clamp(winY, 0, image.H - S);

        var crop = new Img(S, S);
        for (int y = 0; y < S; y++)
        {
            int sy = Math.Clamp(winY + y, 0, image.H - 1);
            int rowSrc = sy * image.W;
            int rowDst = y * S;
            for (int x = 0; x < S; x++)
            {
                int sx = Math.Clamp(winX + x, 0, image.W - 1);
                Array.Copy(image.Rgb, (rowSrc + sx) * 3, crop.Rgb, (rowDst + x) * 3, 3);
            }
        }

        using var maskCrop = new Mat(S, S, MatType.CV_8UC1, Scalar.Black);
        int mx1 = Math.Max(0, winX), my1 = Math.Max(0, winY);
        int mx2 = Math.Min(image.W, winX + S), my2 = Math.Min(image.H, winY + S);
        if (mx2 > mx1 && my2 > my1)
        {
            using var srcRoi = new Mat(mask, new Rect(mx1, my1, mx2 - mx1, my2 - my1));
            using var dstRoi = new Mat(maskCrop, new Rect(mx1 - winX, my1 - winY, mx2 - mx1, my2 - my1));
            srcRoi.CopyTo(dstRoi);
        }

        var cleaned = RunLama(crop, maskCrop);

        var alpha = new byte[S * S];
        System.Runtime.InteropServices.Marshal.Copy(maskCrop.Data, alpha, 0, alpha.Length);
        var result = image.Clone();
        for (int y = 0; y < S; y++)
        {
            int iy = winY + y;
            if (iy < 0 || iy >= image.H) continue;
            for (int x = 0; x < S; x++)
            {
                int ix = winX + x;
                if (ix < 0 || ix >= image.W) continue;
                float a = alpha[y * S + x] / 255f;
                if (a <= 0) continue;
                int dp = (iy * image.W + ix) * 3;
                int sp = (y * S + x) * 3;
                for (int c = 0; c < 3; c++)
                    result.Rgb[dp + c] = Math.Clamp(cleaned.Rgb[sp + c] * a + image.Rgb[dp + c] * (1 - a), 0f, 1f);
            }
        }
        return result;
    }

    /// <summary>固定 512 输入跑 LaMa，返回 0..1 的 512×512 图像。</summary>
    private Img RunLama(Img crop, Mat mask)
    {
        Img src = crop.W == S && crop.H == S ? crop : crop.ResizeAntialias(S, S);
        using var maskRz = new Mat();
        if (mask.Cols == S && mask.Rows == S) mask.CopyTo(maskRz);
        else Cv2.Resize(mask, maskRz, new Size(S, S), 0, 0, InterpolationFlags.Linear);

        int plane = S * S;
        var imgData = new float[3 * plane];
        for (int i = 0; i < plane; i++)
        {
            imgData[i] = src.Rgb[i * 3];
            imgData[plane + i] = src.Rgb[i * 3 + 1];
            imgData[2 * plane + i] = src.Rgb[i * 3 + 2];
        }
        var maskBytes = new byte[plane];
        System.Runtime.InteropServices.Marshal.Copy(maskRz.Data, maskBytes, 0, plane);
        var maskData = new float[plane];
        for (int i = 0; i < plane; i++) maskData[i] = maskBytes[i] / 255f > 0.1f ? 1f : 0f;

        var feeds = new[]
        {
            NamedOnnxValue.CreateFromTensor("image", Ort.Tensor(imgData, 1, 3, S, S)),
            NamedOnnxValue.CreateFromTensor("mask", Ort.Tensor(maskData, 1, 1, S, S)),
        };
        using var res = _sess.Run(feeds);
        var outp = res.First(r => r.Name == "output").AsTensor<float>();

        var small = new Img(S, S);
        for (int i = 0; i < plane; i++)
        {
            small.Rgb[i * 3] = outp[0, 0, i / S, i % S] / 255f;
            small.Rgb[i * 3 + 1] = outp[0, 1, i / S, i % S] / 255f;
            small.Rgb[i * 3 + 2] = outp[0, 2, i / S, i % S] / 255f;
        }
        return small;
    }

    private static Img CropImg(Img src, int x1, int y1, int x2, int y2)
    {
        var dst = new Img(x2 - x1, y2 - y1);
        for (int y = y1; y < y2; y++)
            Array.Copy(src.Rgb, (y * src.W + x1) * 3, dst.Rgb, ((y - y1) * dst.W) * 3, dst.W * 3);
        return dst;
    }

    public void Dispose() => _sess.Dispose();
}
