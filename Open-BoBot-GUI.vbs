Option Explicit

Dim shell, files, project, python
Set shell = CreateObject("WScript.Shell")
Set files = CreateObject("Scripting.FileSystemObject")
project = files.GetParentFolderName(WScript.ScriptFullName)
python = files.BuildPath(project, ".venv\Scripts\pythonw.exe")

If Not files.FileExists(python) Then
    MsgBox "Run Setup-BoBot.ps1 in this folder before opening the GUI.", vbExclamation, "BoBot"
    WScript.Quit 1
End If

shell.CurrentDirectory = project
shell.Run """" & python & """ -m gui.qt_app", 1, False
