using System.Collections.ObjectModel;
using System.Diagnostics;
using System.ComponentModel;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using Microsoft.Win32;
using AIwatermarkremove.Core;

namespace AIwatermarkRemove;

public partial class MainWindow : Window
{
    private enum St { Pending, Loading, Working, Done, NoMark, Partial, ManualDone, Failed, ReadFail }

    private sealed class Item : INotifyPropertyChanged
    {
        public string Path { get; init; } = "";
        public string Name => System.IO.Path.GetFileName(Path);
        public string DisplayName
        {
            get
            {
                var n = Name;
                return n.Length <= 24 ? n : n[..12] + "…" + n[^10..];
            }
        }

        private St _state = St.Pending;
        public St State
        {
            get => _state;
            set { _state = value; OnPropertyChanged(); OnPropertyChanged(nameof(StatusText)); }
        }

        public string Extra = "";

        public string StatusText => _state switch
        {
            St.Pending => L.T("StPending"),
            St.Loading => L.T("StLoading"),
            St.Working => L.T("StWorking"),
            St.Done => L.T("StDone"),
            St.NoMark => L.T("StNoMark"),
            St.Partial => L.T("StPartial"),
            St.ManualDone => L.T("StManual"),
            St.ReadFail => L.T("StReadFail") + (Extra.Length > 0 ? "：" + Extra : ""),
            _ => L.T("StFail") + (Extra.Length > 0 ? "：" + Extra : "")
        };

        private BitmapSource? _thumb;
        public BitmapSource? Thumb
        {
            get => _thumb;
            set { _thumb = value; OnPropertyChanged(); }
        }

        private bool _canDownload;
        public bool CanDownload
        {
            get => _canDownload;
            set { _canDownload = value; OnPropertyChanged(); }
        }

        public BitmapSource? Before;
        public BitmapSource? After;
        public Img? Result;
        public int OrigW, OrigH;

        public void RefreshText() => OnPropertyChanged(nameof(StatusText));

        public event PropertyChangedEventHandler? PropertyChanged;
        private void OnPropertyChanged([CallerMemberName] string? n = null)
            => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(n));
    }

    private static readonly Dictionary<string, string> DarkPalette = new()
    {
        ["Bg"] = "#111418", ["PanelBg"] = "#181C22", ["PanelAlt"] = "#15191E",
        ["LineBrush"] = "#22272E", ["Fg"] = "#E6E6E6", ["Muted"] = "#8B93A1",
        ["PreviewBg"] = "#0C0F13", ["BtnBg"] = "#242A32", ["BtnBorder"] = "#333B45",
        ["BtnHover"] = "#2E3641", ["DisabledFg"] = "#5A6270", ["Accent"] = "#4CAF50",
    };

    private static readonly Dictionary<string, string> LightPalette = new()
    {
        ["Bg"] = "#F3F4F6", ["PanelBg"] = "#FFFFFF", ["PanelAlt"] = "#FAFBFC",
        ["LineBrush"] = "#DCDFE4", ["Fg"] = "#1F2329", ["Muted"] = "#6B7280",
        ["PreviewBg"] = "#E7E9ED", ["BtnBg"] = "#F0F1F4", ["BtnBorder"] = "#D5D8DD",
        ["BtnHover"] = "#E4E7EB", ["DisabledFg"] = "#A3A9B2", ["Accent"] = "#4CAF50",
    };

    private readonly ObservableCollection<Item> _items = new();
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly List<Rect> _marks = new();
    private readonly string[] _cliFiles;
    private readonly bool _autoRun;
    private Pipeline? _pipeline;
    private bool _manualMode;
    private bool _busy;
    private bool _viewAfter;
    private bool _dark = true;
    private Point _dragStart;
    private Rectangle? _rubber;

    public MainWindow()
    {
        InitializeComponent();
        Queue.ItemsSource = _items;
        L.Changed += OnLanguageChanged;
        var raw = Environment.GetCommandLineArgs().Skip(1).ToArray();
        _autoRun = raw.Contains("--auto");
        _cliFiles = raw.Where(a => !a.StartsWith("--") && File.Exists(a)).ToArray();
        Loaded += async (_, _) =>
        {
            ApplyLanguage();
            ApplyTheme(true);
            await InitAsync();
            if (_cliFiles.Length > 0) await AddPathsAsync(_cliFiles);
            if (_autoRun) OnRunClick(this, new RoutedEventArgs());
        };
    }

    // ---------------- i18n / theme ----------------
    private void ApplyLanguage()
    {
        BtnAdd.Content = L.T("AddImage");
        BtnRun.Content = L.T("RunAuto");
        BtnManual.Content = _manualMode ? L.T("ManualExit") : L.T("Manual");
        BtnSaveAll.Content = L.T("SaveAll");
        BtnClear.Content = L.T("ClearList");
        BtnViewBefore.Content = L.T("PreviewOriginal");
        BtnViewAfter.Content = L.T("PreviewFixed");
        BtnUndoLast.Content = L.T("UndoLast");
        BtnUndoAll.Content = L.T("UndoAll");
        BtnManualRun.Content = L.T("StartProcess");
        TxtEmpty.Text = L.T("EmptyHint");
        BtnLang.Content = L.Lang == "zh" ? "EN" : "中";
        foreach (var it in _items) it.RefreshText();
        UpdatePreview();
    }

    private void OnLanguageChanged()
    {
        ApplyLanguage();
        if (_pipeline == null) TxtStatus.Text = L.T("LoadingModels");
        else TxtStatus.Text = L.T("Ready");
    }

    private void OnLangClick(object sender, RoutedEventArgs e)
        => L.SetLang(L.Lang == "zh" ? "en" : "zh");

    private void ApplyTheme(bool dark)
    {
        var palette = dark ? DarkPalette : LightPalette;
        foreach (var kv in palette)
        {
            if (Application.Current.Resources[kv.Key] is SolidColorBrush)
                Application.Current.Resources[kv.Key] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(kv.Value));
        }
    }

    private void OnThemeClick(object sender, RoutedEventArgs e)
    {
        _dark = !_dark;
        ApplyTheme(_dark);
    }

    private void OnGithubClick(object sender, RoutedEventArgs e)
    {
        try
        {
            Process.Start(new ProcessStartInfo("https://github.com/DeadSTone22403/AIwatermarkremove")
            { UseShellExecute = true });
        }
        catch
        {
            // 浏览器打不开时忽略
        }
    }

    // ---------------- startup ----------------
    private static string? FindModelsDir()
    {
        var env = Environment.GetEnvironmentVariable("AIWATERMARK_MODELS");
        if (!string.IsNullOrEmpty(env) && File.Exists(System.IO.Path.Combine(env, "owlv2.onnx"))) return env;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int i = 0; i < 6 && dir != null; i++, dir = dir.Parent)
        {
            var cand = System.IO.Path.Combine(dir.FullName, "models");
            if (File.Exists(System.IO.Path.Combine(cand, "owlv2.onnx"))) return cand;
        }
        return null;
    }

    private async Task InitAsync()
    {
        TxtStatus.Text = L.T("LoadingModels");
        var models = FindModelsDir();
        if (models == null)
        {
            TxtStatus.Text = L.T("ModelsMissing");
            return;
        }
        try
        {
            await Task.Run(() =>
            {
                Assets.Init(models);
                _pipeline = new Pipeline();
            });
            TxtStatus.Text = L.T("Ready");
            BtnRun.IsEnabled = true;
            BtnManual.IsEnabled = true;
        }
        catch (Exception ex)
        {
            TxtStatus.Text = L.T("ModelsFail") + ex.Message;
        }
    }

    // ---------------- queue ----------------
    private static bool IsImage(string p)
    {
        var e = System.IO.Path.GetExtension(p).ToLowerInvariant();
        return e is ".png" or ".jpg" or ".jpeg" or ".webp" or ".bmp";
    }

    private async Task AddPathsAsync(IEnumerable<string> paths)
    {
        foreach (var p in paths)
        {
            if (!IsImage(p) || _items.Any(i => i.Path == p)) continue;
            var item = new Item { Path = p, State = St.Loading };
            _items.Add(item);
            try
            {
                var pair = await Task.Run(() =>
                {
                    var img = Img.FromFile(p);
                    return (MakeBitmap(img, 120), MakeBitmap(img, 1800), img.W, img.H);
                });
                item.Thumb = pair.Item1;
                item.Before = pair.Item2;
                item.OrigW = pair.W;
                item.OrigH = pair.H;
                item.State = St.Pending;
            }
            catch (Exception ex)
            {
                item.Extra = ex.Message;
                item.State = St.ReadFail;
            }
        }
        if (Queue.SelectedIndex < 0 && _items.Count > 0) Queue.SelectedIndex = 0;
        UpdateSaveAllState();
    }

    private async void OnAddClick(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Multiselect = true,
            Filter = $"{L.T("Files")}|*.png;*.jpg;*.jpeg;*.webp;*.bmp|{L.T("AllFiles")}|*.*"
        };
        if (dlg.ShowDialog() == true) await AddPathsAsync(dlg.FileNames);
    }

    private void OnDragOver(object sender, DragEventArgs e)
    {
        e.Effects = e.Data.GetDataPresent(DataFormats.FileDrop) ? DragDropEffects.Copy : DragDropEffects.None;
        e.Handled = true;
    }

    private async void OnDrop(object sender, DragEventArgs e)
    {
        if (e.Data.GetData(DataFormats.FileDrop) is string[] files)
            await AddPathsAsync(files.Where(IsImage));
    }

    private void OnClearClick(object sender, RoutedEventArgs e)
    {
        if (_busy) return;
        _items.Clear();
        _marks.Clear();
        Overlay.Children.Clear();
        TxtEmpty.Visibility = Visibility.Visible;
        ImgBefore.Source = null;
        ImgAfter.Source = null;
        TxtInfo.Text = "";
        BtnViewAfter.IsEnabled = false;
        BtnSaveAll.IsEnabled = false;
        if (_manualMode) OnManualClick(this, new RoutedEventArgs());
    }

    private void OnSelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        _marks.Clear();
        _viewAfter = (Queue.SelectedItem as Item)?.After != null;
        RedrawMarks();
        BtnManualRun.IsEnabled = false;
        UpdatePreview();
    }

    // ---------------- preview ----------------
    private void UpdatePreview()
    {
        var item = Queue.SelectedItem as Item;
        if (item == null)
        {
            ImgBefore.Source = null;
            ImgAfter.Source = null;
            TxtEmpty.Visibility = Visibility.Visible;
            TxtInfo.Text = "";
            return;
        }
        ImgBefore.Source = item.Before;
        ImgAfter.Source = item.After;
        bool showAfter = _viewAfter && item.After != null;
        ImgBefore.Visibility = showAfter ? Visibility.Collapsed : Visibility.Visible;
        ImgAfter.Visibility = showAfter ? Visibility.Visible : Visibility.Collapsed;
        TxtEmpty.Visibility = item.Before == null ? Visibility.Visible : Visibility.Collapsed;
        BtnViewAfter.IsEnabled = item.After != null;
        BtnViewBefore.FontWeight = showAfter ? FontWeights.Normal : FontWeights.Bold;
        BtnViewAfter.FontWeight = showAfter ? FontWeights.Bold : FontWeights.Normal;
        TxtInfo.Text = item.Before != null
            ? $"{item.OrigW}×{item.OrigH}  ·  {item.StatusText}"
            : item.StatusText;
    }

    private void OnViewBefore(object sender, RoutedEventArgs e)
    {
        _viewAfter = false;
        UpdatePreview();
    }

    private void OnViewAfter(object sender, RoutedEventArgs e)
    {
        _viewAfter = true;
        UpdatePreview();
    }

    private void OnPreviewSizeChanged(object sender, SizeChangedEventArgs e) => RedrawMarks();

    // ---------------- auto processing ----------------
    private async void OnRunClick(object sender, RoutedEventArgs e)
    {
        if (_pipeline == null || _busy || _manualMode) return;
        var todo = _items.Where(i => i.State is St.Pending or St.Partial or St.Failed).ToList();
        if (todo.Count == 0)
        {
            TxtStatus.Text = L.T("NoPending");
            return;
        }
        _busy = true;
        BtnRun.IsEnabled = false;
        BtnAdd.IsEnabled = false;
        BtnClear.IsEnabled = false;
        int done = 0;
        foreach (var item in todo)
        {
            item.State = St.Working;
            TxtStatus.Text = L.F("Processing", done + 1, todo.Count, item.Name);
            try
            {
                PipelineResult res;
                await _gate.WaitAsync();
                try
                {
                    res = await Task.Run(() => _pipeline!.Process(item.Path));
                }
                finally
                {
                    _gate.Release();
                }
                item.Result = res.Image;
                item.After = MakeBitmap(res.Image, 1800);
                item.CanDownload = true;
                item.State = res.Status switch
                {
                    "cleaned" => St.Done,
                    "no_watermark" => St.NoMark,
                    _ => St.Partial
                };
                if (ReferenceEquals(Queue.SelectedItem, item))
                {
                    _viewAfter = true;
                    UpdatePreview();
                }
            }
            catch (Exception ex)
            {
                item.Extra = ex.Message;
                item.State = St.Failed;
            }
            done++;
        }
        TxtStatus.Text = L.F("ProcessDone", done, todo.Count);
        _busy = false;
        BtnAdd.IsEnabled = true;
        BtnClear.IsEnabled = true;
        BtnRun.IsEnabled = !_manualMode;
        UpdateSaveAllState();
    }

    // ---------------- saving ----------------
    private static string OutExt(string path)
    {
        var e = System.IO.Path.GetExtension(path).ToLowerInvariant();
        return e is ".jpg" or ".jpeg" ? ".jpg" : ".png";
    }

    private async void OnSaveAllClick(object sender, RoutedEventArgs e)
    {
        var done = _items.Where(i => i.Result != null).ToList();
        if (done.Count == 0)
        {
            TxtStatus.Text = L.T("NoDone");
            return;
        }
        var dlg = new OpenFolderDialog { Title = L.T("SaveAllTitle") };
        if (dlg.ShowDialog() != true) return;
        int ok = 0;
        foreach (var item in done)
        {
            var name = System.IO.Path.GetFileNameWithoutExtension(item.Path) + "clean" + OutExt(item.Path);
            try
            {
                var target = System.IO.Path.Combine(dlg.FolderName, name);
                await Task.Run(() => item.Result!.Save(target, name.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase)));
                ok++;
            }
            catch
            {
                // 单张失败不影响其余
            }
        }
        TxtStatus.Text = L.F("SaveAllDone", ok, done.Count, dlg.FolderName);
    }

    private async void OnRowDownload(object sender, RoutedEventArgs e)
    {
        if ((sender as FrameworkElement)?.DataContext is not Item item || item.Result == null) return;
        var dlg = new SaveFileDialog
        {
            Title = L.T("SaveOneTitle"),
            FileName = System.IO.Path.GetFileNameWithoutExtension(item.Path) + "clean" + OutExt(item.Path),
            Filter = "PNG|*.png|JPEG|*.jpg"
        };
        if (dlg.ShowDialog() != true) return;
        try
        {
            bool jpeg = dlg.FileName.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase);
            await Task.Run(() => item.Result!.Save(dlg.FileName, jpeg));
            TxtStatus.Text = L.T("SavedTo") + dlg.FileName;
        }
        catch (Exception ex)
        {
            TxtStatus.Text = L.T("SaveFail") + ex.Message;
        }
    }

    private void OnRowDelete(object sender, RoutedEventArgs e)
    {
        if ((sender as FrameworkElement)?.DataContext is not Item item) return;
        var r = MessageBox.Show($"{L.T("DeleteConfirm")}\n{item.Name}", L.T("DeleteTitle"),
            MessageBoxButton.YesNo, MessageBoxImage.Question);
        if (r != MessageBoxResult.Yes) return;
        int idx = _items.IndexOf(item);
        _items.Remove(item);
        if (_items.Count > 0 && Queue.SelectedItem == null)
            Queue.SelectedIndex = Math.Min(Math.Max(idx, 0), _items.Count - 1);
        else
            UpdatePreview();
        UpdateSaveAllState();
    }

    private void UpdateSaveAllState()
        => BtnSaveAll.IsEnabled = _items.Any(i => i.Result != null);

    // ---------------- manual selection ----------------
    private void OnManualClick(object sender, RoutedEventArgs e)
    {
        if (_pipeline == null) return;
        if (!_manualMode && Queue.SelectedItem is not Item)
        {
            TxtStatus.Text = L.T("SelectFirst");
            return;
        }
        _manualMode = !_manualMode;
        Overlay.IsHitTestVisible = _manualMode;
        Preview.Cursor = _manualMode ? Cursors.Cross : Cursors.Arrow;
        Overlay.Cursor = _manualMode ? Cursors.Cross : Cursors.Arrow;
        BtnManual.Content = _manualMode ? L.T("ManualExit") : L.T("Manual");
        BtnRun.IsEnabled = !_manualMode;
        var vis = _manualMode ? Visibility.Visible : Visibility.Collapsed;
        BtnUndoLast.Visibility = vis;
        BtnUndoAll.Visibility = vis;
        BtnManualRun.Visibility = vis;
        _viewAfter = false;
        if (!_manualMode)
        {
            _marks.Clear();
            BtnManualRun.IsEnabled = false;
        }
        RedrawMarks();
        UpdatePreview();
        TxtStatus.Text = _manualMode ? L.T("ManualHint") : L.T("Ready");
    }

    private (double ox, double oy, double scale)? ImageRect(Item item)
    {
        if (item.OrigW <= 0 || item.OrigH <= 0) return null;
        double w = Preview.ActualWidth, h = Preview.ActualHeight;
        if (w < 1 || h < 1) return null;
        double s = Math.Min(w / item.OrigW, h / item.OrigH);
        return ((w - item.OrigW * s) / 2, (h - item.OrigH * s) / 2, s);
    }

    private void OnCanvasDown(object sender, MouseButtonEventArgs e)
    {
        if (!_manualMode || Queue.SelectedItem is not Item) return;
        _dragStart = e.GetPosition(Overlay);
        _rubber = new Rectangle
        {
            Stroke = new SolidColorBrush(Color.FromRgb(0x4C, 0xAF, 0x50)),
            StrokeThickness = 2,
            Fill = new SolidColorBrush(Color.FromArgb(45, 0x4C, 0xAF, 0x50))
        };
        Canvas.SetLeft(_rubber, _dragStart.X);
        Canvas.SetTop(_rubber, _dragStart.Y);
        _rubber.Width = 0;
        _rubber.Height = 0;
        Overlay.Children.Add(_rubber);
        Overlay.CaptureMouse();
    }

    private void OnCanvasMove(object sender, MouseEventArgs e)
    {
        if (_rubber == null) return;
        var p = e.GetPosition(Overlay);
        double x = Math.Min(p.X, _dragStart.X), y = Math.Min(p.Y, _dragStart.Y);
        Canvas.SetLeft(_rubber, x);
        Canvas.SetTop(_rubber, y);
        _rubber.Width = Math.Abs(p.X - _dragStart.X);
        _rubber.Height = Math.Abs(p.Y - _dragStart.Y);
    }

    private void OnCanvasUp(object sender, MouseButtonEventArgs e)
    {
        if (_rubber == null) return;
        Overlay.ReleaseMouseCapture();
        var rect = new Rect(Canvas.GetLeft(_rubber), Canvas.GetTop(_rubber), _rubber.Width, _rubber.Height);
        Overlay.Children.Remove(_rubber);
        _rubber = null;
        if (rect.Width < 6 || rect.Height < 6) return;
        if (Queue.SelectedItem is not Item item) return;
        var ir = ImageRect(item);
        if (ir == null) return;
        var (ox, oy, scale) = ir.Value;
        double nx = Math.Clamp((rect.X - ox) / (item.OrigW * scale), 0, 1);
        double ny = Math.Clamp((rect.Y - oy) / (item.OrigH * scale), 0, 1);
        double nw = Math.Min(rect.Width / (item.OrigW * scale), 1 - nx);
        double nh = Math.Min(rect.Height / (item.OrigH * scale), 1 - ny);
        if (nw <= 0.002 || nh <= 0.002) return;

        _marks.Add(new Rect(nx, ny, nw, nh));
        BtnManualRun.IsEnabled = true;
        RedrawMarks();
        TxtStatus.Text = L.F("BoxHint", _marks.Count);
    }

    private void RedrawMarks()
    {
        Overlay.Children.Clear();
        if (Queue.SelectedItem is not Item item) return;
        var ir = ImageRect(item);
        if (ir == null) return;
        for (int i = 0; i < _marks.Count; i++)
        {
            var m = _marks[i];
            double x = ir.Value.ox + m.X * item.OrigW * ir.Value.scale;
            double y = ir.Value.oy + m.Y * item.OrigH * ir.Value.scale;
            double w = m.Width * item.OrigW * ir.Value.scale;
            double h = m.Height * item.OrigH * ir.Value.scale;
            var box = new Rectangle
            {
                Width = w,
                Height = h,
                Stroke = new SolidColorBrush(Color.FromRgb(0x4C, 0xAF, 0x50)),
                StrokeThickness = 2,
                Fill = new SolidColorBrush(Color.FromArgb(30, 0x4C, 0xAF, 0x50))
            };
            Canvas.SetLeft(box, x);
            Canvas.SetTop(box, y);
            Overlay.Children.Add(box);

            var label = new Border
            {
                Background = new SolidColorBrush(Color.FromRgb(0x4C, 0xAF, 0x50)),
                CornerRadius = new CornerRadius(2),
                Padding = new Thickness(4, 0, 4, 0),
                Child = new TextBlock
                {
                    Text = (i + 1).ToString(),
                    Foreground = Brushes.White,
                    FontSize = 11,
                    FontWeight = FontWeights.Bold
                }
            };
            Canvas.SetLeft(label, x);
            Canvas.SetTop(label, y);
            Overlay.Children.Add(label);
        }
    }

    private void OnUndoLast(object sender, RoutedEventArgs e)
    {
        if (_marks.Count == 0) return;
        _marks.RemoveAt(_marks.Count - 1);
        BtnManualRun.IsEnabled = _marks.Count > 0;
        RedrawMarks();
        TxtStatus.Text = L.F("Boxes", _marks.Count);
    }

    private void OnUndoAll(object sender, RoutedEventArgs e)
    {
        _marks.Clear();
        BtnManualRun.IsEnabled = false;
        RedrawMarks();
        TxtStatus.Text = L.T("BoxesCleared");
    }

    private async void OnManualRun(object sender, RoutedEventArgs e)
    {
        if (_pipeline == null || _marks.Count == 0) return;
        if (Queue.SelectedItem is not Item item) return;
        var regions = _marks.Select(m => (m.X, m.Y, m.Width, m.Height)).ToList();
        BtnManualRun.IsEnabled = false;
        item.State = St.Working;
        UpdatePreview();
        TxtStatus.Text = L.T("Repairing");
        try
        {
            PipelineResult res;
            await _gate.WaitAsync();
            try
            {
                res = await Task.Run(() => _pipeline.ProcessManual(item.Path, regions));
            }
            finally
            {
                _gate.Release();
            }
            item.Result = res.Image;
            item.After = MakeBitmap(res.Image, 1800);
            item.CanDownload = true;
            item.State = St.ManualDone;
            _marks.Clear();
            BtnManualRun.IsEnabled = false;
            if (_manualMode) OnManualClick(this, new RoutedEventArgs());
            _viewAfter = true;
            UpdatePreview();
            UpdateSaveAllState();
            TxtStatus.Text = L.T("RepairDone");
        }
        catch (Exception ex)
        {
            item.Extra = ex.Message;
            item.State = St.Failed;
            UpdatePreview();
            TxtStatus.Text = L.T("RepairFail") + ex.Message;
        }
    }

    // ---------------- helpers ----------------
    private static BitmapSource MakeBitmap(Img img, int maxSide)
    {
        Img src = img;
        if (maxSide > 0 && Math.Max(img.W, img.H) > maxSide)
        {
            double s = (double)maxSide / Math.Max(img.W, img.H);
            src = img.ResizeAntialias(Math.Max(1, (int)Math.Round(img.W * s)),
                                      Math.Max(1, (int)Math.Round(img.H * s)));
        }
        var bytes = new byte[src.W * src.H * 3];
        for (int i = 0; i < bytes.Length; i++)
            bytes[i] = (byte)Math.Clamp(MathF.Round(src.Rgb[i] * 255f), 0f, 255f);
        var bmp = BitmapSource.Create(src.W, src.H, 96, 96, PixelFormats.Rgb24, null, bytes, src.W * 3);
        bmp.Freeze();
        return bmp;
    }
}
