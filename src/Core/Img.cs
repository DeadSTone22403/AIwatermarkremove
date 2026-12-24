using System;
using System.Collections.Generic;
using OpenCvSharp;

namespace AIwatermarkremove.Core;

/// <summary>Interleaved RGB float image, values 0..1, row-major (H*W*3).</summary>
public sealed class Img
{
    public int W, H;
    public float[] Rgb;

    public Img(int w, int h)
    {
        W = w; H = h; Rgb = new float[w * h * 3];
    }

    public static Img FromFile(string path)
    {
        using var bgr = Cv2.ImRead(path, ImreadModes.Color);
        if (bgr.Empty()) throw new IOException($"cannot read image: {path}");
        using var rgb = new Mat();
        Cv2.CvtColor(bgr, rgb, ColorConversionCodes.BGR2RGB);
        var img = new Img(rgb.Cols, rgb.Rows);
        byte[] bytes = new byte[img.Rgb.Length];
        System.Runtime.InteropServices.Marshal.Copy(rgb.Data, bytes, 0, bytes.Length);
        for (int i = 0; i < bytes.Length; i++) img.Rgb[i] = bytes[i] / 255f;
        return img;
    }

    public void Save(string path, bool jpeg)
    {
        var bgr = ToBgrMat();
        if (jpeg)
            Cv2.ImWrite(path, bgr, new[] { new ImageEncodingParam(ImwriteFlags.JpegQuality, 95) });
        else
            Cv2.ImWrite(path, bgr);
        bgr.Dispose();
    }

    public Mat ToBgrMat()
    {
        var rgb = new Mat(H, W, MatType.CV_8UC3);
        byte[] bytes = new byte[W * H * 3];
        for (int i = 0; i < bytes.Length; i++)
            bytes[i] = (byte)Math.Clamp(MathF.Round(Rgb[i] * 255f), 0f, 255f);
        System.Runtime.InteropServices.Marshal.Copy(bytes, 0, rgb.Data, bytes.Length);
        var bgr = new Mat();
        Cv2.CvtColor(rgb, bgr, ColorConversionCodes.RGB2BGR);
        rgb.Dispose();
        return bgr;
    }

    public Img Clone()
    {
        var c = new Img(W, H);
        Array.Copy(Rgb, c.Rgb, Rgb.Length);
        return c;
    }

    public float[] ToGray()
    {
        var g = new float[W * H];
        for (int i = 0, p = 0; i < g.Length; i++, p += 3)
            g[i] = 0.2126f * Rgb[p] + 0.7152f * Rgb[p + 1] + 0.0722f * Rgb[p + 2];
        return g;
    }

    /// <summary>Separable bilinear resize with antialias (matches torchvision antialias=True closely).</summary>
    public Img ResizeAntialias(int dw, int dh)
    {
        var dst = new Img(dw, dh);
        var weightsX = ComputeWeights(W, dw);
        var weightsY = ComputeWeights(H, dh);
        var tmp = new float[dw * H * 3];
        // horizontal
        for (int y = 0; y < H; y++)
        {
            int srcRow = y * W * 3;
            for (int x = 0; x < dw; x++)
            {
                var (idx, w) = weightsX[x];
                float r = 0, g = 0, b = 0;
                for (int k = 0; k < idx.Length; k++)
                {
                    int p = srcRow + idx[k] * 3;
                    r += Rgb[p] * w[k];
                    g += Rgb[p + 1] * w[k];
                    b += Rgb[p + 2] * w[k];
                }
                int q = (y * dw + x) * 3;
                tmp[q] = r; tmp[q + 1] = g; tmp[q + 2] = b;
            }
        }
        // vertical
        for (int y = 0; y < dh; y++)
        {
            var (idx, w) = weightsY[y];
            for (int x = 0; x < dw; x++)
            {
                float r = 0, g = 0, b = 0;
                for (int k = 0; k < idx.Length; k++)
                {
                    int p = (idx[k] * dw + x) * 3;
                    r += tmp[p] * w[k];
                    g += tmp[p + 1] * w[k];
                    b += tmp[p + 2] * w[k];
                }
                int q = (y * dw + x) * 3;
                dst.Rgb[q] = r; dst.Rgb[q + 1] = g; dst.Rgb[q + 2] = b;
            }
        }
        return dst;
    }

    /// <summary>PIL-style bilinear without antialias (align_corners=False, plain 2-tap).</summary>
    public Img ResizeBilinear(int dw, int dh)
    {
        var dst = new Img(dw, dh);
        float sx = (float)W / dw, sy = (float)H / dh;
        for (int y = 0; y < dh; y++)
        {
            float fy = (y + 0.5f) * sy - 0.5f;
            int y0 = (int)MathF.Floor(fy);
            float wy = fy - y0;
            int y1 = Math.Clamp(y0 + 1, 0, H - 1);
            y0 = Math.Clamp(y0, 0, H - 1);
            for (int x = 0; x < dw; x++)
            {
                float fx = (x + 0.5f) * sx - 0.5f;
                int x0 = (int)MathF.Floor(fx);
                float wx = fx - x0;
                int x1 = Math.Clamp(x0 + 1, 0, W - 1);
                x0 = Math.Clamp(x0, 0, W - 1);
                int q = (y * dw + x) * 3;
                int p00 = (y0 * W + x0) * 3, p01 = (y0 * W + x1) * 3;
                int p10 = (y1 * W + x0) * 3, p11 = (y1 * W + x1) * 3;
                for (int c = 0; c < 3; c++)
                {
                    float top = Rgb[p00 + c] * (1 - wx) + Rgb[p01 + c] * wx;
                    float bot = Rgb[p10 + c] * (1 - wx) + Rgb[p11 + c] * wx;
                    dst.Rgb[q + c] = top * (1 - wy) + bot * wy;
                }
            }
        }
        return dst;
    }

    private static (int[] idx, float[] w)[] ComputeWeights(int inSize, int outSize)
    {
        float scale = (float)inSize / outSize;
        float support = scale > 1f ? scale : 1f;
        var result = new (int[], float[])[outSize];
        for (int i = 0; i < outSize; i++)
        {
            float center = (i + 0.5f) * scale - 0.5f;
            int lo = (int)MathF.Floor(center - support);
            int hi = (int)MathF.Ceiling(center + support);
            var idx = new List<int>();
            var ws = new List<float>();
            float sum = 0;
            for (int j = lo; j <= hi; j++)
            {
                float d = MathF.Abs(j - center) / support;
                if (d >= 1f) continue;
                if (j < 0 || j >= inSize) continue;   // PyTorch 丢弃越界采样点后重新归一化
                float w = 1f - d;
                idx.Add(j); ws.Add(w); sum += w;
            }
            if (sum <= 0) { idx.Add(Math.Clamp((int)center, 0, inSize - 1)); ws.Add(1f); sum = 1f; }
            var wa = ws.ToArray();
            for (int k = 0; k < wa.Length; k++) wa[k] /= sum;
            result[i] = (idx.ToArray(), wa);
        }
        return result;
    }
}
