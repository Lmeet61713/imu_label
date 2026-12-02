// 启动器：双击后找到 pythonw.exe，拉起 tools\滑窗标注\main.py。
// 编译（在项目根目录）：csc /nologo /target:winexe /platform:anycpu /codepage:65001 ^
//        /r:System.Windows.Forms.dll /out:tools\启动滑窗标注.exe tools\滑窗标注\launcher.cs
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class Program
{
    [STAThread]
    static int Main(string[] args)
    {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar);
        string script = Path.Combine(baseDir, "滑窗标注", "main.py");
        if (!File.Exists(script))
        {
            string alt = Path.Combine(baseDir, "main.py");
            if (File.Exists(alt)) script = alt;
        }
        if (!File.Exists(script))
        {
            MessageBox.Show("找不到主程序：\n" + script +
                "\n\n请把本 exe 放在 night_imu\\tools\\ 目录（与 滑窗标注\\ 同级）。",
                "启动失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }

        string pyw = FindPythonw();
        if (pyw == null)
        {
            MessageBox.Show("找不到 pythonw.exe。\n请确认 Anaconda 已安装，或把 pythonw.exe 加入 PATH。",
                "启动失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }

        string py = Path.Combine(Path.GetDirectoryName(pyw), "python.exe");
        if (!File.Exists(py)) py = pyw;
        if (!CheckDeps(py))
        {
            DialogResult r = MessageBox.Show(
                "Python 环境缺少依赖（PySide6 / cv2 / pandas / numpy / openpyxl）。\n仍要尝试启动吗？",
                "依赖检查", MessageBoxButtons.YesNo, MessageBoxIcon.Warning);
            if (r != DialogResult.Yes) return 1;
        }

        ProcessStartInfo psi = new ProcessStartInfo();
        psi.FileName = pyw;
        string arg = "\"" + script + "\"";
        if (args.Length > 0) arg += " " + string.Join(" ", args);
        psi.Arguments = arg;
        psi.WorkingDirectory = baseDir;
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;
        try
        {
            Process.Start(psi);
            return 0;
        }
        catch (Exception e)
        {
            MessageBox.Show("启动失败：\n" + e.Message, "启动失败",
                MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    static string FindPythonw()
    {
        string[] cands = new string[] {
            @"pythonw",
            @"pythonw",
            @"pythonw",
        };
        for (int i = 0; i < cands.Length; i++)
            if (File.Exists(cands[i])) return cands[i];

        string path = Environment.GetEnvironmentVariable("PATH");
        if (path != null)
        {
            string[] dirs = path.Split(';');
            for (int i = 0; i < dirs.Length; i++)
            {
                string d = dirs[i].Trim().Trim('"');
                if (d.Length == 0) continue;
                try
                {
                    string p = Path.Combine(d, "pythonw.exe");
                    if (File.Exists(p)) return p;
                }
                catch { }
            }
        }
        return null;
    }

    static bool CheckDeps(string py)
    {
        try
        {
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = py;
            psi.Arguments = "-c \"import PySide6, cv2, pandas, numpy, openpyxl\"";
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            Process p = Process.Start(psi);
            if (!p.WaitForExit(30000))
            {
                try { p.Kill(); } catch { }
                return false;
            }
            return p.ExitCode == 0;
        }
        catch { return false; }
    }
}
