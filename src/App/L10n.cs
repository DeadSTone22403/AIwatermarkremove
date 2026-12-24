using System;
using System.Collections.Generic;

namespace AIwatermarkRemove;

public static class L
{
    public static string Lang { get; private set; } = "zh";

    private static readonly Dictionary<string, (string zh, string en)> Map = new()
    {
        ["AddImage"] = ("添加图片", "Add Images"),
        ["RunAuto"] = ("开始自动处理", "Auto Process"),
        ["Manual"] = ("手动框选修复", "Manual Fix"),
        ["ManualExit"] = ("结束框选", "Exit Select"),
        ["SaveAll"] = ("批量保存", "Save All"),
        ["ClearList"] = ("清空列表", "Clear List"),
        ["PreviewOriginal"] = ("预览原图", "Original"),
        ["PreviewFixed"] = ("预览修复图", "Fixed"),
        ["UndoLast"] = ("撤销上次框选", "Undo Last"),
        ["UndoAll"] = ("撤销全部框选", "Undo All"),
        ["StartProcess"] = ("开始处理", "Start"),
        ["EmptyHint"] = ("把图片拖进来，或点「添加图片」", "Drop images here, or click \"Add Images\""),
        ["LoadingModels"] = ("正在加载模型…", "Loading models…"),
        ["Ready"] = ("模型已就绪", "Models ready"),
        ["ModelsMissing"] = ("找不到 models 目录（应与 exe 同级或在项目根）", "models folder not found"),
        ["ModelsFail"] = ("模型加载失败：", "Model load failed: "),
        ["NoPending"] = ("没有待处理的图片", "Nothing to process"),
        ["NoDone"] = ("没有已完成的图片", "No finished images"),
        ["SelectFirst"] = ("请先在左侧选择一张图片", "Select an image first"),
        ["ManualHint"] = ("在图片上拖出要修复的区域（可多处），完成后点「开始处理」",
                          "Drag to select areas, then click \"Start\""),
        ["Boxes"] = ("已框选 {0} 处", "{0} area(s) selected"),
        ["BoxesCleared"] = ("已清空全部框选", "Selection cleared"),
        ["BoxHint"] = ("已框选 {0} 处，点「开始处理」执行修复", "{0} area(s) selected, click \"Start\""),
        ["Repairing"] = ("正在修复框选区域…", "Repairing selected areas…"),
        ["RepairDone"] = ("手动修复完成", "Manual fix done"),
        ["RepairFail"] = ("修复失败：", "Repair failed: "),
        ["SaveFail"] = ("保存失败：", "Save failed: "),
        ["SavedTo"] = ("已保存：", "Saved: "),
        ["SaveAllDone"] = ("已保存 {0}/{1} 张到 {2}", "Saved {0}/{1} images to {2}"),
        ["SaveAllTitle"] = ("选择批量保存目录", "Choose output folder"),
        ["SaveOneTitle"] = ("保存图片", "Save image"),
        ["DeleteTitle"] = ("删除确认", "Delete"),
        ["DeleteConfirm"] = ("确认从列表中删除这张图片？", "Remove this image from the list?"),
        ["Processing"] = ("({0}/{1}) 正在处理 {2}", "({0}/{1}) processing {2}"),
        ["ProcessDone"] = ("处理完成 {0}/{1}", "Finished {0}/{1}"),
        ["StPending"] = ("待处理", "Pending"),
        ["StLoading"] = ("加载中…", "Loading…"),
        ["StWorking"] = ("处理中…", "Working…"),
        ["StDone"] = ("已完成", "Done"),
        ["StNoMark"] = ("未发现水印", "No watermark"),
        ["StPartial"] = ("部分完成", "Partial"),
        ["StManual"] = ("已完成（手动）", "Done (manual)"),
        ["StFail"] = ("失败", "Failed"),
        ["StReadFail"] = ("读取失败", "Read failed"),
        ["RepairingShort"] = ("修复中…", "Repairing…"),
        ["RepairFailShort"] = ("修复失败", "Repair failed"),
        ["Files"] = ("图片", "Images"),
        ["AllFiles"] = ("所有文件", "All files"),
    };

    public static string T(string key) =>
        Map.TryGetValue(key, out var v) ? (Lang == "zh" ? v.zh : v.en) : key;

    public static string F(string key, params object[] args) => string.Format(T(key), args);

    public static event Action? Changed;

    public static void SetLang(string lang)
    {
        if (Lang == lang) return;
        Lang = lang;
        Changed?.Invoke();
    }
}
